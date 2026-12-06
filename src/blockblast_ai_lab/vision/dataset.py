"""Манифест v2: независимые группы устройств/партий, полная разметка кадра."""
import hashlib
import json
from pathlib import Path
from math import isfinite

from .detector import load_image

SCREENS = {"fruit_merge_candidate", "menu", "pause", "game_over", "advertisement", "unknown"}
SPLITS = {"train","validation","test"}


def read_manifest(path: Path):
    if path.stat().st_size>8_000_000:
        raise ValueError("Манифест превышает допустимый размер.")
    manifest=json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(manifest,dict) or type(manifest.get("schema_version")) is not int
            or manifest["schema_version"]!=2 or not isinstance(manifest.get("frames"),list)):
        raise ValueError("Нужен манифест schema_version=2 со списком frames.")
    groups={"device":{}, "session":{}}
    counts=dict.fromkeys(SPLITS,0)
    root=path.parent.resolve()
    for frame in manifest["frames"]:
        if not isinstance(frame,dict) or not isinstance(frame.get("split"),str) or frame["split"] not in SPLITS:
            raise ValueError("Некорректный split.")
        split=frame["split"]
        counts[split]+=1
        for key in groups:
            value=frame.get(key)
            if not isinstance(value,str) or not value.strip() or len(value)>128:
                raise ValueError(f"Нужен анонимный идентификатор {key}.")
            if groups[key].setdefault(value,split)!=split:
                raise ValueError(f"Утечка данных между split: {key}={value}.")
        if frame.get("source") not in ("real","synthetic"):
            raise ValueError("Укажите источник real или synthetic.")
        name=frame.get("image")
        if not isinstance(name,str) or not name.strip():
            raise ValueError("Нужен относительный путь image.")
        image_path=(root/name).resolve()
        if Path(name).is_absolute() or not image_path.is_relative_to(root):
            raise ValueError("Пути изображений должны оставаться внутри каталога манифеста.")
        if not isinstance(frame.get("screen"),str) or frame["screen"] not in SCREENS or type(frame.get("safe_frame")) is not bool:
            raise ValueError("Нужны screen и явный safe_frame.")
        for key in ("fruits","next_queue"):
            if not isinstance(frame.get(key),list) or len(frame[key])>(80 if key=="fruits" else 5):
                raise ValueError(f"Некорректная разметка {key}.")
        if "current" not in frame or "score" not in frame or "record" not in frame:
            raise ValueError("current, score и record обязательны (null, если неприменимо).")
        for key in ("score","record"):
            value=frame[key]
            if value is not None and (type(value) is not int or value<0):
                raise ValueError(f"Некорректная разметка {key}.")
        if frame["screen"]!="fruit_merge_candidate" and (frame["safe_frame"] or frame["fruits"] or frame["next_queue"] or frame["current"] is not None):
            raise ValueError("Неигровой экран не может быть безопасной игровой позицией.")
        if frame["safe_frame"] and (frame["current"] is None or frame["score"] is None or not frame["next_queue"]):
            raise ValueError("Для safe_frame нужна полная игровая разметка.")
    if not all(counts.values()):
        raise ValueError("Требуются непустые train, validation и test.")
    return manifest["frames"]


def validate_object(obj, width, height):
    if not isinstance(obj,dict):
        raise ValueError("Некорректная разметка объекта.")
    level=obj.get("level")
    if type(level) is not int or not 1<=level<=11:
        raise ValueError("level должен быть целым 1–11.")
    values=[obj.get(key) for key in ("x","y","radius")]
    if not all(type(v) in (float,int) and isfinite(v) for v in values):
        raise ValueError("Некорректные координаты объекта.")
    x,y,r=values
    if not (0<=x<width and 0<=y<height and 3<=r<=min(width,height)/2):
        raise ValueError("Координаты/радиус вне допустимого диапазона.")


def iter_frames(path: Path, frames):
    seen=set()
    for frame in frames:
        image=load_image(path.parent/frame["image"])
        digest=hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError("Дублирование пиксельного кадра между записями манифеста.")
        seen.add(digest)
        height,width=image.shape[:2]
        for obj in [*frame["fruits"],*frame["next_queue"],*([frame["current"]] if frame["current"] is not None else [])]:
            validate_object(obj,width,height)
        if any(a["x"]>=b["x"] for a,b in zip(frame["next_queue"],frame["next_queue"][1:])):
            raise ValueError("Очередь размечается слева направо.")
        yield frame,image
