"""Журнал сессии: намерение фиксируется до потенциального ввода."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import tempfile
import time
from uuid import uuid4


def now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path,value):
    temp=None
    try:
        with tempfile.NamedTemporaryFile(mode="w",encoding="utf-8",dir=path.parent,prefix=".agent-",suffix=".tmp",delete=False) as file:
            temp=Path(file.name)
            json.dump(value,file,ensure_ascii=False,allow_nan=False)
            file.write("\n");file.flush();os.fsync(file.fileno())
        for attempt in range(5):
            try:os.replace(temp,path);temp=None;break
            except PermissionError:
                if attempt==4:raise
                time.sleep(.04)
        # В POSIX фиксируем и запись каталога после rename. Windows не
        # поддерживает fsync каталога через стандартный интерфейс Python.
        if os.name!="nt":
            fd=os.open(path.parent,os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
    finally:
        if temp is not None:temp.unlink(missing_ok=True)


class Session:
    def __init__(self,root,serial,package,identity,execute,save_frames,*,transport_id=None,provenance=None):
        root.mkdir(parents=True,exist_ok=True)
        self.path=root/("session-"+datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")+"-"+uuid4().hex[:8])
        self.path.mkdir()
        self.save_frames=save_frames
        self.status={"schema_version":1,"session":str(self.path.resolve()),"serial":serial,"package":package,
                     "model":identity,"provenance":provenance,"execute":execute,"transport_id":transport_id,"started_at":now(),"phase":"starting",
                     "attempted":0,"submitted":0,"confirmed":0,"score":None,"plan":None,"reason":None,
                     "input_sent":False,"input_uncertain":False,"stop_reason":None,"exit_code":None}
        self.event("start",{"serial":serial,"package":package,"execute":execute,"transport_id":transport_id,"model":identity,"provenance":provenance})

    def snapshot(self):
        atomic_json(self.path/"status.json",self.status)

    def event(self,kind,details=None,**changes):
        self.status.update(changes,updated_at=now())
        event={"schema_version":1,"timestamp":self.status["updated_at"],"kind":kind,
               "details":details or {},"attempted":self.status["attempted"],"submitted":self.status["submitted"],
               "confirmed":self.status["confirmed"]}
        with (self.path/"events.jsonl").open("a",encoding="utf-8") as file:
            file.write(json.dumps(event,ensure_ascii=False,allow_nan=False,separators=(",",":"))+"\n")
            file.flush();os.fsync(file.fileno())
        self.snapshot()

    def cancelled(self):
        return (self.path/"STOP").exists()

    def frame(self,label,frame):
        result={"observation":frame.observation.to_dict(),"game_state":frame.state.to_dict(),"timings_ms":frame.timings}
        if self.save_frames:
            name=f"{self.status['attempted']:06d}-{label}-{frame.observation.observation_id}.png"
            with (self.path/name).open("xb") as file:
                file.write(frame.png);file.flush();os.fsync(file.fileno())
            result["frame"]=name
        return result

    def stop(self,reason,stop_reason="stopped",exit_code=0,*,force_uncertain=False):
        uncertain=force_uncertain or self.status["attempted"]>self.status["confirmed"]
        # Если команда была вызвана, её эффект может быть неизвестен при разрыве ADB.
        sent=True if self.status["submitted"] else None if uncertain else False
        # Даже если пользователь остановил сессию, неопределённый ввод нельзя
        # выдавать за успех. stop_reason сохраняет первичную причину.
        if uncertain:exit_code=8
        self.event("stop",{"reason":reason,"stop_reason":stop_reason,"exit_code":exit_code},
                   phase="stopped",reason=reason,stop_reason=stop_reason,exit_code=exit_code,
                   input_sent=sent,input_uncertain=uncertain,finished_at=now())
        return dict(self.status)


def read_status(path):
    if not (path/"status.json").is_file():raise ValueError("Сессия не найдена.")
    value=json.loads((path/"status.json").read_text(encoding="utf-8"))
    if not isinstance(value,dict) or value.get("schema_version")!=1 or not {"phase","attempted","confirmed","execute"}<=value.keys():
        raise ValueError("Некорректный статус сессии.")
    return value


def request_stop(path):
    status=read_status(path)
    if status["phase"]!="stopped":
        try:
            with (path/"STOP").open("x",encoding="utf-8") as file:file.write(now()+"\n")
        except FileExistsError:pass
    return {"session":str(path.resolve()),"phase":status["phase"],"stop_requested":status["phase"]!="stopped"}
