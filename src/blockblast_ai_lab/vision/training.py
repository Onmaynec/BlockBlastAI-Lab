"""Локальное контролируемое обучение цветовой головы; разделение по кадрам."""
import hashlib
import json
from pathlib import Path

import numpy as np
from .classifier import TinyMLP, color_sample, classify
from .detector import load_image


def train_manifest(path: Path, output: Path) -> dict:
    if path.stat().st_size > 8_000_000:
        raise ValueError("Манифест превышает допустимый размер.")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(manifest,dict) and manifest.get("schema_version")==2:
        from .dataset import read_manifest, iter_frames
        datasets = {"train": [], "validation": []}
        for frame,image in iter_frames(path,read_manifest(path)):
            if frame["split"]=="test":
                continue
            for obj in frame["fruits"]:
                datasets[frame["split"]].append((color_sample(image,obj["x"],obj["y"],obj["radius"]),obj["level"]))
        return fit_datasets(datasets,output,2)
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not isinstance(manifest.get("frames"), list):
        raise ValueError("Нужен манифест schema_version=1 со списком frames.")
    datasets = {"train": [], "validation": []}
    seen = set()
    for frame in manifest["frames"]:
        if not isinstance(frame, dict) or frame.get("split") not in datasets or not isinstance(frame.get("image"), str) or not isinstance(frame.get("fruits"), list):
            raise ValueError("Некорректная запись кадра в манифесте.")
        image_path = path.parent / frame["image"]
        image = load_image(image_path)
        digest = hashlib.sha256(image.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError("Дублирование кадра между записями манифеста.")
        seen.add(digest)
        for obj in frame["fruits"]:
            try:
                level, x, y, radius = (obj[k] for k in ("level", "x", "y", "radius"))
                if type(level) is not int or not 1 <= level <= 11 or not all(type(v) in (float, int) and np.isfinite(v) for v in (x,y,radius)):
                    raise ValueError()
                if not 0 <= x < image.shape[1] or not 0 <= y < image.shape[0] or not 3 <= radius <= min(image.shape[:2])/2:
                    raise ValueError()
            except (TypeError, KeyError, ValueError) as exc:
                raise ValueError("Некорректная разметка фрукта.") from exc
            datasets[frame["split"]].append((color_sample(image,x,y,radius), level))
    return fit_datasets(datasets,output,1)


def fit_datasets(datasets,output,schema):
    train, validation = datasets["train"], datasets["validation"]
    if not train or not validation:
        raise ValueError("Нужны отдельные обучающие и проверочные кадры.")
    model = TinyMLP.fit(np.array([h for h,_ in train]), np.array([l for _,l in train]))
    correct = sum(classify(h, None, model)[0] == level for h,level in validation)
    model.save(output)
    return {"manifest_schema":schema,"model": str(output), "train_samples": len(train), "validation_samples": len(validation), "validation_accuracy": correct/len(validation), "validation_metric": "annotated_color_classification_only", "input_sent": False}
