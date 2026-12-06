"""ADB: наблюдение и ограниченный одноразовый ввод в проверенное приложение."""
from dataclasses import asdict, dataclass
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import re
import struct
import subprocess
import zlib
from typing import Callable
from time import monotonic, monotonic_ns

from ..core.config import Settings
from ..core.contracts import FrameGeometry, Observation
from ..core.errors import CaptureError, DeviceError, AdbCancelled, AdbDeadline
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
    def __init__(self, settings: Settings, runner: Callable | None = None):
        self.settings = settings
        self._runner = runner

    def _run(self, *args: str, cancelled=None, deadline=None) -> bytes:
        argv=[self.settings.adb_executable,*args]
        try:
            if cancelled is not None and cancelled():raise AdbCancelled("Запрошена остановка ADB.")
            if deadline is not None and monotonic()>=deadline:raise AdbDeadline("Истёк лимит наблюдения.")
            timeout=self.settings.adb_timeout_s
            if deadline is not None:timeout=min(timeout,max(0.,deadline-monotonic()))
            if self._runner is not None:
                result=self._runner(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,check=False)
            elif cancelled is None and deadline is None:
                result=subprocess.run(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout,check=False)
            else:
                result=run_interruptible(argv,timeout,cancelled,deadline)
        except FileNotFoundError as exc:
            raise DeviceError("ADB не найден. Установите Android Platform Tools или задайте adb.executable.") from exc
        except subprocess.TimeoutExpired as exc:
            if deadline is not None and monotonic()>=deadline:raise AdbDeadline("Истёк лимит наблюдения.") from exc
            raise DeviceError(f"Таймаут команды ADB ({self.settings.adb_timeout_s:g} с).") from exc
        except OSError as exc:
            raise DeviceError(f"Не удалось запустить ADB: {exc}") from exc
        if result.returncode != 0:
            message = result.stderr.decode("utf-8", errors="replace").strip()[:500]
            raise DeviceError(f"Ошибка ADB (код {result.returncode}): {message or 'без сообщения'}")
        return result.stdout

    def pinned(self, device: Device, *, execute: bool=False):
        return PinnedAdbGateway(self,device,execute)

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
        started=monotonic_ns();utc=datetime.now(timezone.utc).isoformat()
        data = self._run("-s", device.serial, "exec-out", "screencap", "-p")
        return captured(device.serial,data,self.settings.capture_max_bytes,started,utc)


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


def captured(serial,data,limit,started,utc):
    geometry=inspect_png(data,limit)
    return Observation.create(serial,geometry,len(data),hashlib.sha256(data).hexdigest(),
                              started_ns=started,started_at=utc),data


def run_interruptible(argv,timeout,cancelled,deadline):
    """Ограниченный по времени локальный adb-клиент, без повторного ввода.

    communicate сохраняет прочитанные байты при TimeoutExpired, поэтому
    повторное ожидание не запускает новую команду и не теряет PNG.
    """
    end=monotonic()+timeout
    with subprocess.Popen(argv,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as process:
        try:
            while True:
                if cancelled is not None and cancelled():
                    raise AdbCancelled("Запрошена остановка ADB; удалённый эффект может быть неизвестен.")
                remaining=end-monotonic()
                if remaining<=0:
                    if deadline is not None and monotonic()>=deadline:
                        raise AdbDeadline("Истёк лимит наблюдения.")
                    raise subprocess.TimeoutExpired(argv,timeout)
                try:
                    out,err=process.communicate(timeout=min(.1,remaining))
                except subprocess.TimeoutExpired:
                    continue
                # Даже если процесс завершился одновременно со STOP, следующий
                # шаг проверит его. Для ввода сохраняем факт успешной отправки.
                return subprocess.CompletedProcess(argv,process.returncode,out,err)
        except BaseException:
            if process.poll() is None:process.kill()
            process.communicate()
            raise


class PinnedAdbGateway:
    """Повторно используем транспорт adb-server, не доверяем новому USB-подключению.

    Клиентские процессы короткоживущие; -t привязывает их к transport_id,
    а не к произвольному устройству с тем же serial. Никаких retry ввода.
    """
    def __init__(self,gateway,device,execute):
        self.gateway=gateway;self.settings=gateway.settings;self.device=device
        self.serial=device.serial;self.cancelled=None;self.deadline=None
        transport=device.attributes.get("transport_id","")
        if not re.fullmatch(r"[1-9][0-9]{0,18}",transport):
            if execute:raise DeviceError("ADB не указал transport_id. Обновите Platform Tools; ввод запрещён.")
            self.selector=("-s",self.serial);self.transport=None
        else:self.selector=("-t",transport);self.transport=transport
        self.execute=execute

    @contextmanager
    def limit(self,deadline):
        old=self.deadline;self.deadline=deadline
        try:yield
        finally:self.deadline=old

    def _run(self,*args):
        return self.gateway._run(*self.selector,*args,cancelled=self.cancelled,deadline=self.deadline)

    def _check_serial(self,serial):
        if serial!=self.serial:raise DeviceError("Попытка сменить устройство внутри сессии.")

    def verify_transport(self):
        # Одна проверка непосредственно перед вводом, а не devices/get-state
        # для каждого кадра. При переподключении ID обычно меняется.
        output=self.gateway._run("devices","-l",cancelled=self.cancelled,deadline=self.deadline)
        device=select_device(parse_devices(output.decode("utf-8",errors="replace")),self.serial)
        if self.transport is not None and device.attributes.get("transport_id")!=self.transport:
            raise DeviceError("Транспорт USB сменился; требуется новый запуск и сверка.")
        if self._run("get-serialno").decode("utf-8",errors="replace").strip()!=self.serial:
            raise DeviceError("Транспорт ADB принадлежит другому устройству.")

    def foreground_package(self,serial):
        self._check_serial(serial)
        return parse_foreground(self._run("shell","dumpsys","window").decode("utf-8",errors="replace"))

    def capture(self,serial):
        self._check_serial(serial)
        start=monotonic_ns();utc=datetime.now(timezone.utc).isoformat()
        data=self._run("exec-out","screencap","-p")
        obs,data=captured(serial,data,self.settings.capture_max_bytes,start,utc)
        return obs,data

    def display_and_focus(self):
        # Фиксированный скрипт, без данных пользователя. Единый shell-вызов
        # сокращает окно между проверками, но не делает их атомарными с input.
        output=self._run("shell","wm size && printf '\\n__BLOCKBLAST_FOCUS__\\n' && dumpsys window").decode("utf-8",errors="replace")
        parts=output.split("__BLOCKBLAST_FOCUS__")
        if len(parts)!=2:raise DeviceError("Не удалось совместно проверить дисплей и активное окно.")
        return parse_display_size(parts[0]),parse_foreground(parts[1])

    def drop(self,observation,package,x,y,*,start=None,max_age_s=5.,cancelled=lambda:False):
        if not self.execute:raise DeviceError("Транспорт открыт без разрешения ввода.")
        if not valid_package(package):raise DeviceError("Некорректный пакет приложения.")
        self._check_serial(observation.serial)
        geometry=observation.geometry
        points=[(x,y)]+([start] if start else [])
        if any(type(px) is not int or type(py) is not int or not 0<=px<geometry.width or not 0<=py<geometry.height for px,py in points):
            raise DeviceError("Координаты ввода выходят за экран.")
        began=monotonic_ns()
        old=self.cancelled;self.cancelled=cancelled
        try:
            if not 0<=(began-observation.monotonic_ns)/1e9<=max_age_s:
                raise DeviceError("Кадр устарел; ввод запрещён.")
            with self.limit(observation.monotonic_ns/1e9+max_age_s):
                self.verify_transport()
                size,active=self.display_and_focus()
            if size!=geometry:raise DeviceError("Размер дисплея отличается от кадра; ввод запрещён.")
            if active!=package:raise DeviceError("Активное приложение сменилось; ввод запрещён.")
            before=monotonic_ns()
            age=(before-observation.monotonic_ns)/1e9
            if not 0<=age<=max_age_s:raise DeviceError("Кадр устарел; ввод запрещён.")
            if cancelled():raise AdbCancelled("Запрошена остановка; ввод запрещён.")
            if start is None:self._run("shell","input","touchscreen","tap",str(x),str(y))
            else:self._run("shell","input","touchscreen","swipe",str(start[0]),str(start[1]),str(x),str(y),"220")
            return {"preflight":(before-began)/1e6,"frame_age_at_input":age*1000,
                    "input":(monotonic_ns()-before)/1e6}
        finally:self.cancelled=old
