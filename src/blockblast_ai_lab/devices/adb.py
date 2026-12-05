"""ADB: наблюдение и ограниченный одноразовый ввод в проверенное приложение."""
from dataclasses import asdict, dataclass
import hashlib
import re
import struct
import subprocess
import zlib
from typing import Callable
from time import monotonic_ns

from ..core.config import Settings
from ..core.contracts import FrameGeometry, Observation
from ..core.errors import CaptureError, DeviceError
from .preference import selected_serial

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True, slots=True)
class Device:
    serial: str
    state: str
    attributes: dict[str, str]

    def to_dict(self) -> dict:
        return asdict(self)


def parse_devices(output: str) -> list[Device]:
    devices: list[Device] = []
    found_header = False
    for line in output.splitlines():
        line = line.strip()
        if line == "List of devices attached":
            found_header = True
            continue
        if not found_header or not line or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            raise DeviceError("Неизвестный формат списка устройств ADB.")
        serial, state = parts[:2]
        if state == "no" and len(parts) > 2 and parts[2] == "permissions":
            state = "no permissions"
        attrs = dict(token.split(":", 1) for token in parts[2:] if ":" in token)
        if any(device.serial == serial for device in devices):
            raise DeviceError("ADB вернул повторяющиеся идентификаторы устройств.")
        devices.append(Device(serial, state, attrs))
    if not found_header:
        raise DeviceError("ADB не вернул заголовок списка устройств.")
    return devices


def select_device(devices: list[Device], serial: str | None = None) -> Device:
    if serial is None:
        if not devices:
            raise DeviceError("Устройства ADB не найдены. Подключите телефон по USB, включите отладку по USB и подтвердите доступ.")
        if len(devices) != 1:
            raise DeviceError("Подключено несколько устройств. Укажите --serial явно.")
        device = devices[0]
    else:
        if not re.fullmatch(r"[^\s\x00-\x1f\x7f]+", serial) or serial.startswith("-"):
            raise DeviceError("Некорректный serial устройства.")
        device = next((item for item in devices if item.serial == serial), None)
        if device is None:
            raise DeviceError(f"Устройство {serial} не найдено.")
    if device.state != "device":
        raise DeviceError(f"Устройство {device.serial} недоступно: {device.state}.")
    if not re.fullmatch(r"[^\s\x00-\x1f\x7f]+", device.serial) or device.serial.startswith("-"):
        raise DeviceError("ADB вернул недопустимый serial устройства.")
    return device


def inspect_png(data: bytes, max_bytes: int) -> FrameGeometry:
    """Проверяет контейнер PNG, размеры, контрольные суммы и завершённость.

    Это проверка формата, не декодирование пикселей и не распознавание игры.
    """
    if len(data) > max_bytes:
        raise CaptureError("Размер кадра превышает настроенный лимит.")
    if not data.startswith(PNG_SIGNATURE):
        raise CaptureError("ADB не вернул PNG-кадр.")
    pos = len(PNG_SIGNATURE)
    geometry = None
    has_idat = False
    while pos + 12 <= len(data):
        length, kind = struct.unpack_from(">I4s", data, pos)
        end = pos + 12 + length
        if end > len(data):
            break
        body = data[pos + 8:pos + 8 + length]
        crc = struct.unpack_from(">I", data, pos + 8 + length)[0]
        if zlib.crc32(body, zlib.crc32(kind)) & 0xFFFFFFFF != crc:
            raise CaptureError("Контрольная сумма блока PNG не совпадает.")
        if geometry is None:
            if kind != b"IHDR" or length != 13:
                raise CaptureError("Отсутствует корректный заголовок PNG.")
            width, height = struct.unpack_from(">II", body)
            try:
                geometry = FrameGeometry(width, height)
            except ValueError as exc:
                raise CaptureError(str(exc)) from exc
        elif kind == b"IHDR":
            raise CaptureError("Повторный заголовок PNG.")
        if kind == b"IDAT" and length > 0:
            has_idat = True
        if kind == b"IEND":
            if length == 0 and end == len(data) and has_idat:
                return geometry
            break
        pos = end
    raise CaptureError("PNG-кадр неполный или повреждён.")


class AdbGateway:
    def __init__(self, settings: Settings, runner: Callable = subprocess.run):
        self.settings = settings
        self._runner = runner

    def _run(self, *args: str) -> bytes:
        try:
            result = self._runner([self.settings.adb_executable, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=self.settings.adb_timeout_s, check=False)
        except FileNotFoundError as exc:
            raise DeviceError("ADB не найден. Установите Android Platform Tools или задайте adb.executable.") from exc
        except subprocess.TimeoutExpired as exc:
            raise DeviceError(f"Таймаут команды ADB ({self.settings.adb_timeout_s:g} с).") from exc
        except OSError as exc:
            raise DeviceError(f"Не удалось запустить ADB: {exc}") from exc
        if result.returncode != 0:
            message = result.stderr.decode("utf-8", errors="replace").strip()[:500]
            raise DeviceError(f"Ошибка ADB (код {result.returncode}): {message or 'без сообщения'}")
        return result.stdout

    def version(self) -> str:
        output = self._run("version").decode("utf-8", errors="replace").strip()
        if not output:
            raise DeviceError("ADB не вернул версию.")
        return output

    def devices(self) -> list[Device]:
        return parse_devices(self._run("devices", "-l").decode("utf-8", errors="replace"))

    def connect(self, serial: str | None = None) -> Device:
        device = select_device(self.devices(), serial if serial is not None else selected_serial(self.settings.data_dir))
        state = self._run("-s", device.serial, "get-state").decode("utf-8", errors="replace").strip()
        if state != "device":
            raise DeviceError(f"Устройство {device.serial} сменило состояние: {state or 'неизвестно'}.")
        return device

    def capture(self, serial: str | None = None) -> tuple[Observation, bytes]:
        device = self.connect(serial)
        data = self._run("-s", device.serial, "exec-out", "screencap", "-p")
        geometry = inspect_png(data, self.settings.capture_max_bytes)
        return Observation.create(device.serial, geometry, len(data), hashlib.sha256(data).hexdigest()), data


    def foreground_package(self, serial: str) -> str:
        # Только активное окно. Не ищем произвольные пакеты в дампе.
        device=self.connect(serial)
        output=self._run("-s",device.serial,"shell","dumpsys","window").decode("utf-8",errors="replace")
        return parse_foreground(output)

    def display_geometry(self, serial: str) -> FrameGeometry:
        output=self._run("-s",serial,"shell","wm","size").decode("utf-8",errors="replace")
        return parse_display_size(output)

    def drop(self, observation: Observation, package: str, x: int, y: int, *,
             start: tuple[int,int] | None=None, max_age_s: float=5., cancelled=lambda:False) -> None:
        """Одна команда, без повторов. Подтверждение результата делает агент."""
        if not valid_package(package):raise DeviceError("Некорректный пакет приложения.")
        serial=observation.serial
        self.connect(serial)
        geometry=observation.geometry
        points=[(x,y)]+([start] if start else [])
        if any(type(px) is not int or type(py) is not int or not 0<=px<geometry.width or not 0<=py<geometry.height for px,py in points):
            raise DeviceError("Координаты ввода выходят за экран.")
        if self.display_geometry(serial)!=geometry:
            raise DeviceError("Размер дисплея отличается от кадра; ввод запрещён.")
        if self.foreground_package(serial)!=package:
            raise DeviceError("Активное приложение сменилось; ввод запрещён.")
        age=(monotonic_ns()-observation.monotonic_ns)/1e9
        if not 0<=age<=max_age_s:
            raise DeviceError("Кадр устарел; ввод запрещён.")
        if cancelled():raise DeviceError("Запрошена остановка; ввод запрещён.")
        if start is None:self._run("-s",serial,"shell","input","touchscreen","tap",str(x),str(y))
        else:self._run("-s",serial,"shell","input","touchscreen","swipe",str(start[0]),str(start[1]),str(x),str(y),"220")


_PACKAGE=re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)+")


def valid_package(package):
    return isinstance(package,str) and _PACKAGE.fullmatch(package) is not None


def parse_foreground(output):
    def extract(key):
        matches=[]
        for line in output.splitlines():
            if line.strip().startswith(key+"="):
                match=re.search(r"(?:^|\s)([A-Za-z][A-Za-z0-9_.]*)/[A-Za-z0-9_.$]+(?=\s|[}])",line)
                matches.append(match.group(1) if match else None)
        return matches
    current=extract("mCurrentFocus");focused=extract("mFocusedApp")
    if len(set(current))!=1 or not valid_package(current[0]):
        raise DeviceError("Не удалось однозначно определить активное окно Android.")
    package=current[0]
    if focused and set(focused)!={package}:
        raise DeviceError("Активное окно и приложение Android не совпадают.")
    return package


def parse_display_size(output):
    sizes={}
    for line in output.splitlines():
        match=re.fullmatch(r"(Physical|Override) size:\s*(\d+)x(\d+)",line.strip())
        if match:
            name=match[1]
            if name in sizes:raise DeviceError("Неоднозначный размер дисплея.")
            sizes[name]=tuple(map(int,match.groups()[1:]))
    if "Physical" not in sizes:raise DeviceError("Не удалось определить размер дисплея.")
    try:return FrameGeometry(*sizes.get("Override",sizes["Physical"]))
    except ValueError as exc:raise DeviceError(str(exc)) from exc
