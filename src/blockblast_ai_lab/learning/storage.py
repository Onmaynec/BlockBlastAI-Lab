"""Lossless-архив: исходная SHA-256 и манифест неизменны."""
import gzip
import hashlib
import re
import shutil

from .checkpoints import _atomic,_checkpoint_data,load_manifest


def generations(root):
    return sorted(int(m[1]) for p in root.glob("generation-*.json")
                  if (m:=re.fullmatch(r"generation-(\d{8})\.json",p.name)))


def usage(root):
    sizes={"raw_bytes":0,"archive_bytes":0,"experience_bytes":0,"other_bytes":0}
    for path in root.iterdir():
        if not path.is_file():continue
        name=path.name
        key=("raw_bytes" if name.endswith(".pt") else "archive_bytes" if name.endswith(".pt.gz")
             else "experience_bytes" if name.startswith("experience-") and name.endswith(".json.gz") else "other_bytes")
        try:sizes[key]+=path.stat().st_size
        except FileNotFoundError:continue
    return {**sizes,"total_bytes":sum(sizes.values()),"free_bytes":shutil.disk_usage(root).free}


def compact(root,keep_raw=3):
    """Только под run_lock. Удаляется только доказанная точная копия."""
    if type(keep_raw) is not int or not 1<=keep_raw<=1000:raise ValueError("Сохраняйте 1–1000 несжатых поколений.")
    latest=load_manifest(root)["generation"]
    all_gens=generations(root);protected=set(all_gens[-keep_raw:])|{latest}
    count=saved=0
    for gen in all_gens:
        if gen in protected:continue
        raw=root/f"generation-{gen:08d}.pt"
        if not raw.is_file():continue
        manifest=load_manifest(root,gen)
        original=_checkpoint_data(root,manifest)
        archive=raw.with_suffix(".pt.gz")
        if not archive.exists():
            compressed=gzip.compress(original,compresslevel=5,mtime=0)
            if len(compressed)>=len(original):continue
            _atomic(archive,lambda f:f.write(compressed))
        # При прерывании после публикации архива останутся обе копии.
        try:
            with gzip.open(archive,"rb") as file:restored=file.read(len(original)+1)
        except (OSError,EOFError) as exc:raise ValueError("Повреждён архив; исходник сохранён.") from exc
        if hashlib.sha256(restored).hexdigest()!=manifest["sha256"] or restored!=original:
            raise ValueError("Архив не совпадает с исходником; исходник сохранён.")
        if archive.stat().st_size>=len(original):continue
        gained=len(original)-archive.stat().st_size
        try:raw.unlink()
        except PermissionError:continue  # Windows: другой читатель ещё держит файл.
        count+=1;saved+=gained
    return {"archived":count,"saved_bytes":saved,"storage":usage(root)}
