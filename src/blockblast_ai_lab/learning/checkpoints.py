"""Локальный реестр поколений: неизменяемые файлы, атомарный latest и блокировка."""
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import torch

from ..sim.experiments import canonical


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


def sha256(path):
    digest=hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda:file.read(1024*1024),b""):digest.update(chunk)
    return digest.hexdigest()


def _atomic(path,writer,replace=False):
    if path.exists() and not replace:raise ValueError(f"Файл уже существует: {path}.")
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w+b",dir=path.parent,prefix=".generation-",suffix=".tmp",delete=False) as file:
            temp=Path(file.name);writer(file);file.flush();os.fsync(file.fileno())
        if path.exists() and not replace:raise ValueError(f"Файл уже существует: {path}.")
        os.replace(temp,path)
        temp=None
    finally:
        if temp is not None:temp.unlink(missing_ok=True)


def _json(path,value,replace=False):
    data=canonical(value).encode("utf-8")
    _atomic(path,lambda f:f.write(data+b"\n"),replace)


def exists(root):
    return (root/"latest.json").is_file()


def save_generation(root,trainer,experience,previous=None):
    """Вызывать только под run_lock. Старые поколения не удаляются."""
    root.mkdir(parents=True,exist_ok=True)
    generations=[int(m[1]) for p in root.iterdir() if (m:=re.fullmatch(r"(?:generation|experience)-(\d{8})\.(?:pt|pt\.gz|json|json\.gz)",p.name))]
    generation=max(generations,default=0)+1
    if generation>99999999:raise ValueError("Исчерпан диапазон поколений.")
    stem=f"generation-{generation:08d}"
    checkpoint=root/(stem+".pt")
    state=trainer.state();state["generation"]=generation
    _atomic(checkpoint,lambda file:torch.save(state,file))
    manifest={"schema_version":1,"generation":generation,"previous_generation":previous,"architecture":"object_transformer_v1",
              "checkpoint":checkpoint.name,"sha256":sha256(checkpoint),"bytes":checkpoint.stat().st_size,
              "steps":trainer.steps,"updates":trainer.updates,"bc_samples":trainer.bc_samples,"bc_updates":trainer.bc_updates,
              "completed_episodes":trainer.completed_episodes,"device":str(trainer.device),"parameters":trainer.parameters,
              "metrics":trainer.last_metrics,"experience":None}
    if experience is not None:
        experience=dict(experience)
        experience["generation"]=generation;experience["source_generation"]=previous
        path=root/f"experience-{generation:08d}.json.gz"
        data=canonical(experience).encode("utf-8")
        if len(data)>256*1024*1024:raise ValueError("Запись опыта превышает 256 МиБ.")
        compressed=gzip.compress(data,compresslevel=5,mtime=0)
        _atomic(path,lambda f:f.write(compressed))
        manifest["experience"]={"file":path.name,"sha256":sha256(path),"bytes":path.stat().st_size,"records":len(experience["records"])}
    _json(root/(stem+".json"),manifest)
    _json(root/"latest.json",manifest,replace=True)
    return manifest


def _checkpoint_data(root,manifest):
    """Проверяется исходный поток байтов, независимо от формата хранения."""
    size=manifest.get("bytes")
    if type(size) is not int or not 0<size<=512*1024*1024:
        raise ValueError("Некорректный размер checkpoint.")
    path=root/manifest["checkpoint"]
    try:
        try:
            with path.open("rb") as file:data=file.read(size+1)
        except FileNotFoundError:
            with gzip.open(path.with_suffix(".pt.gz"),"rb") as file:data=file.read(size+1)
    except (OSError,EOFError) as exc:
        raise ValueError("Нарушена целостность checkpoint. Не перезаписывайте старые поколения.") from exc
    if len(data)!=size or hashlib.sha256(data).hexdigest()!=manifest.get("sha256"):
        raise ValueError("Нарушена целостность checkpoint. Не перезаписывайте старые поколения.")
    return data


def load_manifest(root,generation=None,*,verify=True):
    if generation is not None and (type(generation) is not int or not 1<=generation<=99999999):raise ValueError("Некорректное поколение.")
    path=root/("latest.json" if generation is None else f"generation-{generation:08d}.json")
    if not path.is_file():raise ValueError("Поколение не найдено. Сначала запустите learn train.")
    if path.stat().st_size>1024*1024:raise ValueError("Повреждён манифест.")
    manifest=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest,dict) or manifest.get("schema_version")!=1 or manifest.get("architecture")!="object_transformer_v1":
        raise ValueError("Несовместимый манифест.")
    gen=manifest.get("generation")
    if type(gen) is not int or not 1<=gen<=99999999 or generation is not None and gen!=generation or manifest.get("checkpoint")!=f"generation-{gen:08d}.pt":
        raise ValueError("Некорректный манифест поколения.")
    if verify:_checkpoint_data(root,manifest)
    exp=manifest.get("experience")
    if exp is not None:
        if not isinstance(exp,dict) or exp.get("file")!=f"experience-{gen:08d}.json.gz":raise ValueError("Некорректный указатель опыта.")
        file=root/exp["file"]
        if verify and (not file.is_file() or file.stat().st_size!=exp.get("bytes") or sha256(file)!=exp.get("sha256")):
            raise ValueError("Нарушена целостность опыта.")
    return manifest


def load_checkpoint(root,generation=None):
    manifest=load_manifest(root,generation)
    try:state=torch.load(io.BytesIO(_checkpoint_data(root,manifest)),map_location="cpu",weights_only=True)
    except Exception as exc:raise ValueError("Не удалось безопасно прочитать checkpoint: "+str(exc)) from exc
    if not isinstance(state,dict) or state.get("generation")!=manifest["generation"]:
        raise ValueError("Снимок не соответствует манифесту.")
    for key in ("steps","updates","bc_samples","bc_updates","completed_episodes"):
        if state.get(key)!=manifest.get(key):raise ValueError("Счётчики снимка не соответствуют манифесту.")
    return manifest,state
