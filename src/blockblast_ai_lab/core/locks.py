"""Блокировки ОС для каталогов обучения и устройств одного пользователя."""
import contextlib
import hashlib
import os
from pathlib import Path


@contextlib.contextmanager
def run_lock(root: Path,*,busy_message="Этот каталог уже занят обучением."):
    root.mkdir(parents=True,exist_ok=True)
    file=(root/".training.lock").open("a+b")
    locked=False
    try:
        # Блокировка ОС снимается и при аварийном завершении процесса.
        if os.name=="nt":
            import msvcrt
            file.seek(0,os.SEEK_END)
            if file.tell()==0:file.write(b"0");file.flush()
            file.seek(0)
            try:msvcrt.locking(file.fileno(),msvcrt.LK_NBLCK,1)
            except OSError as exc:raise ValueError(busy_message) from exc
        else:
            import fcntl
            try:fcntl.flock(file.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except OSError as exc:raise ValueError(busy_message) from exc
        locked=True
        yield
    finally:
        if locked:
            if os.name=="nt":
                file.seek(0);msvcrt.locking(file.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(file.fileno(),fcntl.LOCK_UN)
        file.close()


def device_root(serial: str) -> Path:
    identity=hashlib.sha256(serial.encode("utf-8")).hexdigest()
    return Path.home()/".blockblast-ai-lab"/"device-locks"/identity


def device_lock(serial: str):
    """Один serial — одна блокировка независимо от --config/--data-dir.

    Пространство имён общее для процессов данного пользователя ОС. Файл
    нельзя удалять во время работы; сама блокировка снимается ядром ОС.
    """
    return run_lock(device_root(serial),busy_message="На этом устройстве уже запущена сессия агента.")
