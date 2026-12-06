"""Барьер неопределённого ввода, независимый от каталога сессий.

Все операции изменения выполняются под device_lock. Маркер записывается
раньше intent, снимается только после fsync подтверждения или явной сверки.
Старые журналы и статусы не переписываются и не выдаются за учебный опыт.
"""
import hashlib
import json
from pathlib import Path

from ..core.errors import RecoveryRequired
from ..core.locks import device_root
from .session import atomic_json, now, read_status


def _json(path):
    value=json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value,dict):
        raise ValueError("Ожидался JSON-объект.")
    return value


def _digest(path):
    try:
        # Потоковое чтение: журналы длинных сессий могут быть большими.
        with path.open("rb") as source:
            return hashlib.file_digest(source,"sha256").hexdigest()
    except FileNotFoundError:
        return None


def evidence(path):
    """Читаем обе версии состояния; оборванная строка не означает успех."""
    path=path.resolve()
    status=None
    problems=[]
    try:
        status=read_status(path)
        if (not isinstance(status.get("serial"),str) or not isinstance(status.get("package"),str)
                or type(status["execute"]) is not bool
                or any(type(status.get(k)) is not int or status[k]<0 for k in ("attempted","submitted","confirmed"))
                or not status["confirmed"]<=status["submitted"]<=status["attempted"]):
            raise ValueError("Некорректные поля статуса.")
    except (ValueError,OSError,KeyError,TypeError):
        status=None;problems.append("status_invalid")
    counts=(0,0,0);first=True;journal_identity=None
    try:
        with (path/"events.jsonl").open("rb") as journal:
            for line in journal:
                if not line.endswith(b"\n"):
                    problems.append("journal_partial");break
                try:
                    event=json.loads(line)
                    if not isinstance(event,dict) or event.get("schema_version")!=1:
                        raise ValueError()
                    values=tuple(event[k] for k in ("attempted","submitted","confirmed"))
                    if any(type(n) is not int or n<0 for n in values):
                        raise ValueError()
                    kind=event.get("kind")
                    if first:
                        if kind!="start":raise ValueError()
                        details=event.get("details",{})
                        if (isinstance(details,dict) and isinstance(details.get("serial"),str)
                                and isinstance(details.get("package"),str)):
                            journal_identity=(details["serial"],details["package"])
                    elif kind=="start":raise ValueError()
                    first=False
                    da,ds,dc={"intent":(1,0,0),"submitted":(0,1,0),"confirmed":(0,0,1)}.get(kind,(0,0,0))
                    expected=tuple(a+b for a,b in zip(counts,(da,ds,dc)))
                    if (values!=expected or not values[2]<=values[1]<=values[0]
                            or values[0]-values[2]>1):
                        raise ValueError()
                    counts=values
                except (ValueError,TypeError,KeyError,UnicodeError):
                    problems.append("journal_invalid");break
        if first:problems.append("journal_empty")
    except OSError:
        problems.append("journal_missing")
    if status is not None:
        if journal_identity and journal_identity!=(status["serial"],status["package"]):
            problems.append("identity_mismatch")
        if counts!=tuple(status[k] for k in ("attempted","submitted","confirmed")):
            problems.append("journal_status_mismatch")
        if status.get("input_uncertain") or status["attempted"]>status["confirmed"]:
            problems.append("status_uncertain")
    if counts[0]>counts[2]:problems.append("journal_uncertain")
    hashes={name:_digest(path/name) for name in ("status.json","events.jsonl")}
    return {"session":str(path),"serial":status.get("serial") if status else journal_identity[0] if journal_identity else None,
            "package":status.get("package") if status else journal_identity[1] if journal_identity else None,"problems":problems,
            "journal_counts":list(counts),"hashes":hashes}


class RecoveryGuard:
    def __init__(self,serial):
        self.serial=serial
        self.path=device_root(serial)/"recovery.json"

    def read(self):
        try:
            value=_json(self.path)
        except FileNotFoundError:
            return None
        except (ValueError,OSError) as exc:
            raise RecoveryRequired(f"Повреждён барьер ввода: {self.path}. Ввод запрещён.") from exc
        if (value.get("schema_version")!=1 or value.get("serial")!=self.serial
                or value.get("state") not in ("pending","resolved")
                or not isinstance(value.get("session"),str) or not Path(value["session"]).is_absolute()
                or not isinstance(value.get("package"),str)
                or type(value.get("attempt")) is not int or value["attempt"]<1):
            raise RecoveryRequired(f"Некорректный барьер ввода: {self.path}.")
        return value

    def pending(self):
        value=self.read()
        return value if value and value["state"]=="pending" else None

    def arm(self,session,observation_id):
        if self.pending():
            raise RecoveryRequired("Предыдущий ввод не сверён.")
        self.path.parent.mkdir(parents=True,exist_ok=True)
        atomic_json(self.path,{"schema_version":1,"state":"pending","serial":self.serial,
                              "session":str(session.path.resolve()),"package":session.status["package"],
                              "attempt":session.status["attempted"]+1,"observation_id":observation_id,"at":now()})

    def resolve(self,session,reason,attempt):
        pending=self.pending()
        if not pending or pending["session"]!=str(Path(session).resolve()) or pending["attempt"]!=attempt:
            raise RecoveryRequired("Барьер ввода не совпал с сессией; ввод запрещён.")
        atomic_json(self.path,{**pending,"state":"resolved","resolved_at":now(),"resolution":reason})

    def _acknowledged(self,path,report):
        try:ack=_json(path/"recovery.json")
        except (ValueError,OSError):return False
        return (ack.get("schema_version")==1 and ack.get("serial")==self.serial
                and ack.get("session")==report["session"] and ack.get("hashes")==report["hashes"]
                and ack.get("resolution")=="manual_reconciled")

    def require_clear(self,roots):
        pending=self.pending()
        if pending:
            raise RecoveryRequired("Неопределённый ввод. Выполните agent recover --session "
                                   f'"{pending["session"]}" после осмотра телефона.')
        # Миграция 0.6.2: старые сессии не имели глобального барьера.
        # Проверяем оба известных корня, включая выбранный --session-dir.
        seen=set()
        for root in roots:
            root=Path(root).resolve()
            if root in seen or not root.exists():continue
            seen.add(root)
            if not root.is_dir():raise RecoveryRequired(f"Некорректный каталог сессий: {root}")
            for path in sorted(root.glob("session-*")):
                if not path.is_dir():continue
                report=evidence(path)
                if "identity_mismatch" in report["problems"]:
                    raise RecoveryRequired(f"Идентичность сессии противоречива: {path}. Требуется ручная проверка файлов.")
                if report["serial"] not in (None,self.serial):continue
                if report["problems"] and not self._acknowledged(path,report):
                    raise RecoveryRequired(f'Требуется сверка старой сессии: agent recover --session "{path.resolve()}".')

    def report(self,path):
        path=path.resolve()
        if not path.is_dir():raise ValueError("Сессия не найдена.")
        pending=self.pending()
        if pending and pending["session"]!=str(path):
            raise RecoveryRequired(f'Сначала сверить сессию "{pending["session"]}".')
        report=evidence(path)
        if "identity_mismatch" in report["problems"]:
            raise RecoveryRequired("Идентичность сессии противоречива; требуется ручная проверка файлов.")
        if report["serial"] not in (None,self.serial):
            raise RecoveryRequired("Сессия принадлежит другому устройству.")
        if pending:
            if report["package"] not in (None,pending["package"]):
                raise RecoveryRequired("Пакет в маркере и журнале не совпадает.")
            report.update(serial=self.serial,package=pending["package"],pending_attempt=pending["attempt"])
        elif report["serial"]!=self.serial or not report["package"]:
            raise RecoveryRequired("Не удалось определить устройство и пакет старой сессии; требуется ручная проверка файлов.")
        report["requires_recovery"]=bool(pending or (report["problems"] and not self._acknowledged(path,report)))
        return report

    def acknowledge(self,path,report,observation):
        """Сохраняем доказательство новой позиции; старый ход не подтверждаем."""
        # Повторно проверяем файлы непосредственно перед записью.
        if self.report(path)!=report:
            raise RecoveryRequired("Журнал изменился во время сверки.")
        if not report["requires_recovery"]:return
        atomic_json(path.resolve()/"recovery.json",
                    {"schema_version":1,"session":report["session"],"serial":self.serial,
                     "package":report["package"],"hashes":report["hashes"],
                     "resolution":"manual_reconciled","at":now(),"observation":observation})
        if "pending_attempt" in report:
            self.resolve(path,"manual_reconciled",report["pending_attempt"])
