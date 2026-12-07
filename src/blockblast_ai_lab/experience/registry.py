"""Импорт завершённых журналов без ADB, разделение подтверждённого и спорного.

SHA-256 обнаруживает повреждение, не доказывает подлинность устройства.
Решение ручного проверяющего обязательно и отдельно от исходного журнала.
"""
from collections import Counter
from dataclasses import fields
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import sys
import tempfile

import cv2
import numpy as np

from .. import __version__
from ..agent.state import outcome, ready, same_position, to_policy_observation
from ..core.locks import run_lock
from ..sim.experiments import canonical, digest
from ..vision.classifier import bootstrap
from ..vision.contracts import Fruit, GameState
from ..vision.detector import decode_image

MAX_JSON = 64 * 1024 * 1024
HEX = re.compile(r"[0-9a-f]{64}")
SPLITS = ("train", "validation", "test")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def capture_provenance(classifier, confidence, pinned):
    model = classifier or bootstrap()
    return {"schema_version": 1, "version": __version__, "transport": "pinned_adb" if pinned else "external",
            "python": sys.version.split()[0], "opencv": cv2.__version__, "numpy": np.__version__,
            "min_confidence": confidence,
            "vision_weights_sha256": digest([p.tolist() for p in (model.w1, model.b1, model.w2, model.b2)])}


def bounded(path, limit=MAX_JSON):
    with path.open("rb") as file:
        data = file.read(limit + 1)
    require(len(data) <= limit, "Файл превышает лимит размера.")
    return data


def parsed(data):
    def invalid(_):
        raise ValueError("Неконечное число в JSON.")
    def pairs(rows):
        value = {}
        for k, v in rows:
            require(k not in value, "Повтор ключа JSON.")
            value[k] = v
        return value
    return json.loads(data, parse_constant=invalid, object_pairs_hook=pairs)


def atom_new(path, value):
    """Атомарная публикация без замены под блокировкой реестра."""
    require(not path.exists(), "Запись уже существует; перезапись запрещена.")
    data = canonical(value).encode("utf-8") + b"\n"
    require(len(data) <= MAX_JSON, "Запись превышает лимит.")
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
            temp = Path(file.name)
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        # hardlink атомарно запрещает перезапись даже при внешней гонке.
        os.link(temp, path)
        if os.name != "nt":
            fd = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def envelope(payload):
    return {"schema_version": 1, "sha256": digest(payload), "payload": payload}


def verified(path):
    item = parsed(bounded(path))
    require(isinstance(item, dict) and item.get("schema_version") == 1 and
            isinstance(item.get("payload"), dict) and item.get("sha256") == digest(item["payload"]),
            "Нарушена целостность записи: " + path.name)
    return item


def finite_number(x, low, high):
    return type(x) in (int, float) and math.isfinite(x) and low <= x <= high


def state_from_dict(raw):
    require(isinstance(raw, dict) and raw.get("schema_version") == 1 and
            raw.get("source") == "fruit_merge_vision" and raw.get("input_allowed") is False,
            "Неподдерживаемый GameState.")
    require(type(raw.get("width")) is int and type(raw.get("height")) is int and
            100 <= raw["width"] <= 8192 and 100 <= raw["height"] <= 8192, "Некорректный размер GameState.")
    require(raw.get("agent_stable") is True and raw.get("tracking_uncertain") is False and
            type(raw.get("agent_queue_prefix")) is int and raw["agent_queue_prefix"] > 0,
            "Нет подтверждённой серии наблюдений.")
    require(raw.get("profile_id") == "portrait-9x20" and raw.get("profile_version") == 1 and
            raw.get("content_rect") == [0, 0, raw["width"], raw["height"]], "Профиль не подтверждён.")
    require(isinstance(raw.get("board"), dict) and isinstance(raw.get("warnings"), list) and
            all(isinstance(w, str) for w in raw["warnings"]), "Некорректная геометрия/предупреждения.")
    def fruit(obj):
        require(isinstance(obj, dict), "Нет объекта.")
        require(type(obj.get("level")) is int or obj.get("level") is None, "Некорректный уровень.")
        require(all(finite_number(obj.get(k), 0, 8192) for k in ("x", "y", "radius")) and
                finite_number(obj.get("confidence"), 0, 1), "Некорректные признаки объекта.")
        for k in ("class_confidence", "class_margin", "geometry_support"):
            require(obj.get(k) is None or finite_number(obj[k], 0, 1), "Некорректный confidence.")
        return Fruit(**{f.name: obj[f.name] for f in fields(Fruit) if f.name in obj})
    for k in ("fruits", "next_queue"):
        require(isinstance(raw.get(k), list) and len(raw[k]) <= (80 if k=="fruits" else 5), "Некорректный список объектов.")
    require(raw["agent_queue_prefix"] <= len(raw["next_queue"]), "Некорректный префикс очереди.")
    require(finite_number(raw.get("anchor_confidence"), 0, 1) and finite_number(raw.get("score_confidence"), 0, 1),
            "Нет оценок якорей/счёта.")
    args = {f.name: raw[f.name] for f in fields(GameState) if f.name in raw}
    args.update(fruits=tuple(fruit(v) for v in raw["fruits"]), current=fruit(raw["current"]),
                next_queue=tuple(fruit(v) for v in raw["next_queue"]), warnings=tuple(raw["warnings"]),
                content_rect=tuple(raw["content_rect"]))
    return GameState(**args)


def frame_evidence(root, frame, serial, confidence):
    require(isinstance(frame, dict), "Нет кадра.")
    state = state_from_dict(frame["game_state"])
    ready(state, confidence)
    obs = frame["observation"]
    require(isinstance(obs, dict) and obs.get("schema_version") == 1 and obs.get("serial") == serial and
            obs.get("geometry") == {"width": state.width, "height": state.height}, "Наблюдение не совпадает с устройством/геометрией.")
    require(isinstance(obs.get("observation_id"), str) and 1 <= len(obs["observation_id"]) <= 128 and
            type(obs.get("monotonic_ns")) is int and obs["monotonic_ns"] > 0 and
            isinstance(obs.get("sha256"), str) and HEX.fullmatch(obs["sha256"]), "Некорректное наблюдение.")
    name = frame.get("frame")
    require(isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]+\.png", name), "Нет сохранённого PNG; нужен --save-frames.")
    path = root / name
    require(not path.is_symlink() and path.resolve().parent == root.resolve(), "Некорректный путь кадра.")
    data = bounded(path, 32*1024*1024)
    require(len(data) == obs.get("capture_bytes") and sha(data) == obs["sha256"] and data.startswith(b"\x89PNG\r\n\x1a\n"),
            "SHA-256 или размер кадра не совпадает.")
    image = decode_image(data)
    require(image.shape[:2] == (state.height, state.width), "Размер PNG не совпадает.")
    return state, obs, {"frame": name, "observation_id": obs["observation_id"], "sha256": obs["sha256"]}


def audit_session(root, status, events, source):
    require(isinstance(status, dict) and status.get("schema_version") == 1 and status.get("phase") == "stopped",
            "Импортируйте только завершённую сессию; активный или аварийный журнал не является датасетом.")
    require(isinstance(status.get("serial"), str) and bool(status["serial"]) and isinstance(status.get("package"), str),
            "Нет идентификатора сессии.")
    model = status.get("model")
    provenance = status.get("provenance")
    modern = (isinstance(provenance, dict) and provenance.get("schema_version") == 1 and
              isinstance(provenance.get("version"), str) and
              isinstance(provenance.get("vision_weights_sha256"), str) and HEX.fullmatch(provenance["vision_weights_sha256"]) and
              finite_number(provenance.get("min_confidence"), .60, 1) and isinstance(model, dict) and
              isinstance(model.get("sha256"), str) and HEX.fullmatch(model["sha256"]) and
              type(model.get("generation")) is int and model["generation"] > 0 and
              type(model.get("action_bins")) is int and 3 <= model["action_bins"] <= 129)
    # Legacy сохраняется только как карантин, реальный источник не выводится из имени файла.
    trusted_origin = bool(modern and (source == "synthetic" or
                          (provenance.get("transport") == "pinned_adb" and isinstance(status.get("transport_id"),str) and status["transport_id"].isdigit() and int(status["transport_id"]) > 0)))
    require(events and events[0].get("kind") == "start" and events[-1].get("kind") == "stop", "Нет полного start/stop.")
    start=events[0]["details"]
    require(all(start.get(k) == status.get(k) for k in ("serial","package","execute","transport_id","model","provenance")
                if k in start or k not in ("model","provenance")), "Несовпадение start/status.")
    require(type(status.get("execute")) is bool, "Некорректный режим сессии.")
    counts = [0, 0, 0]
    pending = None
    planned = None
    rows = []
    observed_ids = set()
    observed_hashes = set()
    for i, event in enumerate(events):
        kind = event.get("kind")
        require(event.get("schema_version")==1 and kind in ("start","observe","plan","intent","submitted","confirmed","diagnostic","stop") and
                isinstance(event.get("details"),dict) and (kind!="start" or i==0) and (kind!="stop" or i==len(events)-1),
                "Неизвестное или лишнее событие.")
        d = event["details"]
        if kind=="plan":
            require(pending is None, "План после незавершённого intent.")
            planned=d
        elif kind=="intent":
            require(status["execute"] and pending is None and planned is not None, "Непоследовательный intent.")
            counts[0]+=1
            pending={"attempt":counts[0],"status":"uncertain","reason":"Нет подтверждения результата.","intent":d,"planned":planned,"submitted":False}
            planned=None
        elif kind=="submitted":
            require(pending is not None and not pending["submitted"], "submitted без intent.")
            counts[1]+=1;pending["submitted"]=True
        elif kind=="confirmed":
            require(pending is not None and pending["submitted"], "confirmed без submitted.")
            counts[2]+=1
            row={"attempt":pending["attempt"],"status":"rejected","reason":"Нет метаданных или проверенного транспорта."}
            if trusted_origin:
                try:
                    intent=pending["intent"]; confidence=provenance["min_confidence"]
                    prior,op,pe=frame_evidence(root,pending["planned"]["before"],status["serial"],confidence)
                    before,ob,be=frame_evidence(root,intent["before"],status["serial"],confidence)
                    after,oa,ae=frame_evidence(root,d["after"],status["serial"],confidence)
                    require(op["monotonic_ns"]<ob["monotonic_ns"] and same_position(prior,before,confidence) and
                            pending["planned"]["plan"]==intent["plan"], "Нет согласованной перепроверки плана.")
                    require(ob["monotonic_ns"]<oa["monotonic_ns"] and ob["observation_id"]!=oa["observation_id"] and
                            ob["sha256"]!=oa["sha256"] and not ({ob["observation_id"],oa["observation_id"]}&observed_ids) and
                            not ({ob["sha256"],oa["sha256"]}&observed_hashes), "Повтор или нарушенный порядок кадров.")
                    require(outcome(before,after,confidence)=="confirmed" and type(d.get("score_delta")) is int and
                            d["score_delta"]==after.score-before.score, "Переход не подтверждён повторной проверкой.")
                    plan=intent["plan"]; index=plan.get("action_index"); bins=model["action_bins"]
                    require(plan.get("model")==model and type(index) is int and 0<=index<bins and
                            finite_number(plan.get("u"),0,1) and abs(plan["u"]-index/(bins-1))<1e-8, "План и модель не согласованы.")
                    b=prior.board; w=b["width"]; margin=max(4,round(w*.005))
                    lo=math.ceil(b["x"]+prior.current.radius+margin);hi=math.floor(b["x"]+w-prior.current.radius-margin)
                    x=min(hi,max(lo,round(b["x"]+(prior.current.radius/w+plan["u"]*(1-2*prior.current.radius/w))*w)))
                    require(lo<=hi and type(plan.get("x")) is int and plan["x"]==x and type(plan.get("y")) is int and
                            plan.get("gesture") in ("tap","swipe"), "Координаты действия не согласованы.")
                    expected_y=b["y"]+max(8,round(b["height"]*.02)) if plan["gesture"]=="tap" else round(prior.current.y)
                    expected_start=None if plan["gesture"]=="tap" else [round(prior.current.x),round(prior.current.y)]
                    require(plan["y"]==expected_y and plan.get("start")==expected_start, "Жест не согласован.")
                    planned_obs=to_policy_observation(prior,counts[2]-1,confidence)
                    # Повторяем геометрический фильтр для именно отправленной координаты.
                    sent=(x-b["x"])/w; radius=planned_obs["current_radius"]; landing=planned_obs["height"]-radius
                    for particle in planned_obs["particles"]:
                        rr=radius+particle["radius"]; dx=abs(sent-particle["x"])
                        if dx<rr:landing=min(landing,particle["y"]-math.sqrt(max(0.,rr*rr-dx*dx)))
                    require(landing>=radius+margin/w,"Действие не проходит геометрический фильтр.")
                    before_obs=to_policy_observation(before,counts[2]-1,confidence)
                    after_obs=to_policy_observation(after,counts[2],confidence)
                    row.update(status="confirmed",reason="Проверены журнал, кадры и переход; требуется ручная разметка.",
                               before=before_obs,after=after_obs,policy_observation=planned_obs,action_index=index,action_bins=bins,
                               sent_x=(x-b["x"])/w,score_delta=d["score_delta"],profile={"id":before.profile_id,"version":before.profile_version},
                               frames=[be,ae],plan_frame=pe)
                    observed_ids.update((ob["observation_id"],oa["observation_id"]))
                    observed_hashes.update((ob["sha256"],oa["sha256"]))
                except (ValueError,TypeError,KeyError,OSError,AttributeError,OverflowError,cv2.error) as exc:
                    row["reason"]="Проверка отклонена: "+str(exc)
            rows.append(row);pending=None
        values=[event.get(k) for k in ("attempted","submitted","confirmed")]
        require(all(type(v) is int for v in values) and values==counts, "Нарушены счётчики журнала.")
    require(all(type(status.get(k)) is int for k in ("attempted","submitted","confirmed")) and
            counts==[status[k] for k in ("attempted","submitted","confirmed")], "Журнал и статус расходятся.")
    if pending:
        rows.append({"attempt":pending["attempt"],"status":"uncertain","reason":"Нет подтверждения результата."})
    require(status.get("input_uncertain") is True or pending is None, "Статус скрывает неопределённый ввод.")
    return rows, model if modern else None, provenance if modern else None


def load_registry(root):
    meta=parsed(bounded(root/"registry.json",4096))
    require(isinstance(meta,dict) and meta.get("schema_version")==1 and isinstance(meta.get("salt"),str) and HEX.fullmatch(meta["salt"]) and meta.get("split_unit") in ("device","party"),
            "Некорректный реестр.")
    entries={}
    for path in sorted(root.glob("session-*.json")):
        item=verified(path); p=item["payload"]; sid=p.get("session_id")
        require(isinstance(sid,str) and HEX.fullmatch(sid) and path.name=="session-"+sid+".json" and
                sid not in entries and p.get("split") in SPLITS and p.get("source") in ("real","synthetic") and
                isinstance(p.get("records"),list), "Некорректная запись реестра.")
        entries[sid]=item
    groups={}; hashes=set()
    for item in entries.values():
        p=item["payload"]
        require(isinstance(p.get("device_group"),str) and HEX.fullmatch(p["device_group"]) and
                isinstance(p.get("split_group"),str) and HEX.fullmatch(p["split_group"]) and
                groups.setdefault(p["split_group"],p["split"])==p["split"], "Утечка группы между split.")
        for row in p["records"]:
            for f in row.get("frames",[]):
                require(f["sha256"] not in hashes,"Дублирование кадров реестра.");hashes.add(f["sha256"])
    return meta,entries


def import_session(root, session, split, source, split_unit="device", party_id=None):
    require(split in SPLITS and source in ("real","synthetic"), "Укажите split и источник.")
    require(split_unit in ("device","party") and (split_unit=="device" and party_id is None or
            split_unit=="party" and isinstance(party_id,str) and 1<=len(party_id.strip())<=128),
            "Для --split-by party нужен анонимный --party-id; device не использует этот параметр.")
    data=bounded(session/"events.jsonl"); status_data=bounded(session/"status.json",1024*1024)
    require(data.endswith(b"\n"), "Журнал оборван; импорт запрещён.")
    events=[parsed(line) for line in data.splitlines()]
    require(len(events)<=500000 and all(isinstance(e,dict) for e in events), "Некорректный журнал.")
    status=parsed(status_data)
    try:
        rows,model,provenance=audit_session(session,status,events,source)
    except (KeyError,TypeError,AttributeError,OverflowError) as exc:
        raise ValueError("Повреждённый журнал сессии.") from exc
    require(data==bounded(session/"events.jsonl") and status_data==bounded(session/"status.json",1024*1024), "Сессия изменена при импорте.")
    sid=sha(data)
    with run_lock(root,busy_message="Реестр опыта занят."):
        if not (root/"registry.json").exists():
            require(not list(root.glob("session-*.json")), "Отсутствуют метаданные существующего реестра.")
            atom_new(root/"registry.json",{"schema_version":1,"salt":secrets.token_hex(32),"split_unit":split_unit})
        meta,entries=load_registry(root)
        require(meta["split_unit"]==split_unit,"Способ разделения уже закреплён за реестром.")
        device=sha((meta["salt"]+"\0"+status["serial"]).encode())
        group=device if split_unit=="device" else sha((device+"\0"+party_id.strip()).encode())
        require(sid not in entries, "Журнал уже импортирован.")
        seen={f["sha256"] for entry in entries.values() for r in entry["payload"]["records"] for f in r.get("frames",[])}
        require(not any(f["sha256"] in seen for r in rows for f in r.get("frames",[])), "Повтор кадров между сессиями.")
        require(not any(e["payload"]["split_group"]==group and e["payload"]["split"]!=split for e in entries.values()),
                "Одна группа (устройство/партия) не может присутствовать в разных split.")
        payload={"session_id":sid,"source":source,"split":split,"device_group":device,"split_group":group,"split_unit":split_unit,
                 "journal_sha256":sid,"status_sha256":sha(status_data),"model":model,"provenance":provenance,"records":rows}
        item=envelope(payload);atom_new(root/("session-"+sid+".json"),item)
    return {"session":sid,"sha256":item["sha256"],"counts":dict(Counter(r["status"] for r in rows)),
            "training_eligible":0,"split_unit":split_unit,"input_sent":False}


def review_session(root, review_path, session):
    review=parsed(bounded(review_path,1024*1024))
    require(isinstance(review,dict) and review.get("schema_version")==1 and
            isinstance(review.get("session_id"),str) and HEX.fullmatch(review["session_id"]) and
            isinstance(review.get("reviewer"),str) and 1<=len(review["reviewer"].strip())<=128 and
            isinstance(review.get("decisions"),list) and bool(review["decisions"]), "Некорректный файл ручной проверки.")
    with run_lock(root,busy_message="Реестр опыта занят."):
        _,entries=load_registry(root);sid=review["session_id"]
        require(sid in entries and review.get("session_sha256")==entries[sid]["sha256"], "Проверка не привязана к записи.")
        p=entries[sid]["payload"]
        require(sha(bounded(session/"events.jsonl"))==sid and sha(bounded(session/"status.json",1024*1024))==p["status_sha256"],
                "Исходная сессия изменилась.")
        for row in p["records"]:
            if row["status"]=="confirmed":
                for frame in [*row["frames"],row["plan_frame"]]:
                    name=frame["frame"]
                    require(re.fullmatch(r"[A-Za-z0-9_-]+\.png",name) and not (session/name).is_symlink() and
                            sha(bounded(session/name,32*1024*1024))==frame["sha256"], "Исходный PNG изменён.")
        candidates={r["attempt"] for r in entries[sid]["payload"]["records"] if r["status"]=="confirmed"}
        decisions={}
        for d in review["decisions"]:
            require(isinstance(d,dict) and type(d.get("attempt")) is int and d["attempt"] in candidates and
                    d["attempt"] not in decisions and d.get("decision") in ("accept","reject"), "Можно проверять только подтверждённый уникальный ход.")
            decisions[d["attempt"]]=d["decision"]
        require(set(decisions)==candidates, "Нужны решения по всем подтверждённым ходам сессии.")
        atom_new(root/("review-"+sid+".json"),envelope(review))
    return {"session":sid,"accepted":sum(v=="accept" for v in decisions.values()),"rejected":sum(v=="reject" for v in decisions.values()),"input_sent":False}


def approved(root, source, split=None):
    """Проверенные записи одного источника. Не смешивает синтетику и реальный опыт."""
    _,entries=load_registry(root)
    rows=[];counts=Counter();hashes=[]
    for sid,item in entries.items():
        p=item["payload"]
        if p["source"]!=source or (split is not None and p["split"]!=split):continue
        counts.update(r["status"] for r in p["records"])
        path=root/("review-"+sid+".json")
        if not path.exists():continue
        review=verified(path); result=review["payload"]
        require(result.get("session_sha256")==item["sha256"] and result.get("session_id")==sid, "Проверка не совпадает с записью.")
        decisions={d["attempt"]:d["decision"] for d in result["decisions"]}
        require(set(decisions)=={r["attempt"] for r in p["records"] if r["status"]=="confirmed"} and
                len(decisions)==len(result["decisions"]) and all(d in ("accept","reject") for d in decisions.values()), "Повреждённая ручная проверка.")
        hashes.append({"session":sid,"sha256":item["sha256"],"review_sha256":review["sha256"]})
        for row in p["records"]:
            if row["status"]=="confirmed" and decisions.get(row["attempt"])=="accept":
                rows.append({**row,"session_id":sid,"split":p["split"],"device_group":p["device_group"],
                             "model":p["model"],"source":source,"split_unit":p["split_unit"],"split_group":p["split_group"]})
            elif decisions.get(row["attempt"])=="reject":counts["review_rejected"]+=1
    counts["approved"]=len(rows)
    return rows,dict(counts),hashes
