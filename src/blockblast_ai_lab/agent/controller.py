"""Состояния агента: наблюдение → план → перепроверка → ввод → подтверждение."""
from dataclasses import dataclass,field,replace
from contextlib import nullcontext
from collections import deque
import sys
import os
import shutil
import time

from ..core.errors import CaptureError,DeviceError,AdbCancelled,AdbDeadline,RecoveryRequired
from ..devices.adb import PinnedAdbGateway
from ..vision.detector import analyze,decode_image,overlay
import cv2
import numpy as np
from ..vision.tracker import Tracker
from .state import (UnsafeState,ObservationTimeout,UnknownScreen,ContradictoryTransition,
                    StopRequested,DiskLimit,ready,same_position,outcome,frame_checks,trusted_queue,diagnostics)
from .session import Session


@dataclass(frozen=True)
class LiveFrame:
    observation: object
    state: object
    png: bytes
    timings: dict=field(default_factory=dict)


class Observer:
    def __init__(self,gateway,serial,package,classifier=None,min_confidence=.60):
        self.gateway=gateway;self.serial=serial;self.package=package
        self.classifier=classifier;self.tracker=Tracker();self.min_confidence=min_confidence
        self.verified=deque(maxlen=3);self.latest=None;self.last_observation_ns=None

    def reset(self):
        self.tracker=Tracker();self.verified.clear();self.last_observation_ns=None

    def capture(self,deadline=None):
        scope=self.gateway.limit(deadline) if isinstance(self.gateway,PinnedAdbGateway) else nullcontext()
        started=time.monotonic_ns()
        with scope:
            if self.gateway.foreground_package(self.serial)!=self.package:
                raise DeviceError("Активное приложение сменилось; агент остановлен.")
            focused=time.monotonic_ns()
            obs,png=self.gateway.capture(self.serial)
        captured=time.monotonic_ns()
        if obs.serial!=self.serial:
            raise DeviceError("Кадр получен от другого устройства.")
        image=decode_image(png);decoded=time.monotonic_ns()
        state=analyze(image,self.classifier)
        if (state.width,state.height)!=(obs.geometry.width,obs.geometry.height):
            raise CaptureError("Размер распознанного кадра не совпадает с PNG.")
        # На некоторых ОС соседние наблюдения могут иметь одинаковую метку.
        # Не придумываем время и не засчитываем такой кадр в согласованную серию.
        stamp=obs.monotonic_ns/1e9
        if self.last_observation_ns is not None:
            if obs.monotonic_ns<self.last_observation_ns:
                self.reset()
                raise CaptureError("Временная отметка кадра регрессировала.")
            if stamp<=self.last_observation_ns/1e9:
                self.reset()
        self.last_observation_ns=obs.monotonic_ns
        had_previous=self.tracker.previous is not None
        state=self.tracker.update(state,stamp)
        if had_previous and state.motion_stable is None:
            self.verified.clear()
        try:frame_checks(state,self.min_confidence)
        except UnsafeState:
            self.verified.clear()
        else:
            if any(not same_position(old,state,self.min_confidence,first_only=True) for old in self.verified):
                self.verified.clear()
            self.verified.append(state)
        prefix=None
        if len(self.verified)==3:
            queues=[tuple(f.level for f in trusted_queue(s,self.min_confidence)) for s in self.verified]
            prefix=0
            for values in zip(*queues):
                if len(set(values))!=1:break
                prefix+=1
        state=replace(state,agent_stable=len(self.verified)==3 and bool(prefix),agent_queue_prefix=prefix)
        self.latest=LiveFrame(obs,state,png,{"focus":(focused-started)/1e6,
                            "capture":(captured-focused)/1e6,"decode":(decoded-captured)/1e6,
                            "vision_tracking":(time.monotonic_ns()-decoded)/1e6})
        return self.latest


def same_visual_region(before,after):
    # Реклама под полем не входит в область сравнения. Проверка разрешает
    # мелкие анимации, но не крупные неожиданно появившиеся перекрытия.
    a=decode_image(before.png);b=decode_image(after.png)
    if a.shape!=b.shape:return False
    top=round(a.shape[0]*.05);bottom=before.state.board["y"]+before.state.board["height"]
    a=cv2.resize(a[top:bottom],(180,300),interpolation=cv2.INTER_AREA)
    b=cv2.resize(b[top:bottom],(180,300),interpolation=cv2.INTER_AREA)
    return float((np.max(cv2.absdiff(a,b),axis=2)>28).mean())<=.07


def check_cancel(cancelled):
    if cancelled():raise StopRequested("Остановка запрошена пользователем.")


def pause(seconds,cancelled):
    deadline=time.monotonic()+max(0.,seconds)
    while True:
        check_cancel(cancelled)
        remaining=deadline-time.monotonic()
        if remaining<=0:return
        time.sleep(min(.1,remaining))


def wait_for_state(observer,timeout,interval,min_confidence,cancelled,prior=None):
    """После действия требуются новые стабильные кадры + доказательства перехода."""
    deadline=time.monotonic()+timeout
    reason="Состояние не подтверждено."
    while time.monotonic()<deadline:
        check_cancel(cancelled)
        try:frame=observer.capture(deadline)
        except AdbDeadline:break
        except AdbCancelled as exc:raise StopRequested(str(exc)) from exc
        check_cancel(cancelled)
        if time.monotonic()>=deadline:break
        if frame.state.screen!="fruit_merge_candidate":
            raise UnknownScreen("Неизвестный экран (включая возможное окончание партии или рекламу).")
        try:
            ready(frame.state,min_confidence)
        except UnsafeState as exc:
            reason=str(exc)
        else:
            if prior is None:return frame
            flag=outcome(prior.state,frame.state,min_confidence)
            if flag=="confirmed":return frame
            if flag=="contradiction":raise ContradictoryTransition("Наблюдаемый переход противоречит счёту, геометрии, рангам или очереди.")
            reason="Изменение поля и очереди не подтверждено."
        pause(min(interval,max(0.,deadline-time.monotonic())),cancelled)
    raise ObservationTimeout("Таймаут ожидания: "+reason)


def inspect(gateway,serial,classifier,timeout,interval,min_confidence,save_frame=None,overlay_path=None):
    outputs=[p for p in (save_frame,overlay_path) if p is not None]
    if len({p.resolve() for p in outputs})!=len(outputs):raise ValueError("Кадр и разметка должны иметь разные имена.")
    for p in outputs:
        if p.suffix.lower()!=".png" or p.exists():raise ValueError(f"Нужен новый PNG-файл: {p}.")
    device=gateway.connect(serial)
    if isinstance(gateway,PinnedAdbGateway):
        raise ValueError("Для inspect требуется базовый ADB gateway.")
    from ..devices.adb import AdbGateway
    if isinstance(gateway,AdbGateway):
        gateway=gateway.pinned(device)
        gateway.verify_transport()
    package=gateway.foreground_package(device.serial)
    observer=Observer(gateway,device.serial,package,classifier,min_confidence)
    # Отдаём даже неподтверждённое наблюдение, но не разрешаем действия.
    last=None
    deadline=time.monotonic()+timeout;reason="Состояние не подтверждено."
    while time.monotonic()<deadline:
        try:last=observer.capture(deadline)
        except AdbDeadline:break
        if isinstance(gateway,PinnedAdbGateway) and time.monotonic()>=deadline:
            reason="Истёк лимит наблюдения.";break
        try:
            ready(last.state,min_confidence);reason=None;break
        except UnsafeState as exc:reason=str(exc)
        if last.state.screen!="fruit_merge_candidate":break
        time.sleep(interval)
    if last is None:raise UnsafeState("Не получен кадр.")
    result={"kind":"inspect","serial":device.serial,"package":package,"ready":reason is None,
            "reason":reason,"observation":last.observation.to_dict(),"game_state":last.state.to_dict(),
            "diagnostics":diagnostics(last.state,min_confidence),"timings_ms":last.timings,"transport_id":gateway.transport if isinstance(gateway,PinnedAdbGateway) else None,"input_sent":False}
    if save_frame:
        save_frame.parent.mkdir(parents=True,exist_ok=True)
        with save_frame.open("xb") as file:file.write(last.png)
        result["frame"]=str(save_frame.resolve())
    if overlay_path:
        ok,encoded=cv2.imencode(".png",overlay(decode_image(last.png),last.state))
        if not ok:raise ValueError("Не удалось создать разметку.")
        overlay_path.parent.mkdir(parents=True,exist_ok=True)
        with overlay_path.open("xb") as file:file.write(encoded.tobytes())
        result["overlay"]=str(overlay_path.resolve())
    return result


def diagnostic_frame(session,frame,images,min_free_mib,max_session_mib):
    """Локальные доказательства последнего кадра даже без --save-frames."""
    result={"observation":frame.observation.to_dict(),"game_state":frame.state.to_dict(),"timings_ms":frame.timings}
    if not images:
        result["images_skipped"]="disabled"
        return result
    # Сначала оценка необходимого места. Мягкие лимиты не обходятся ради PNG.
    raw=frame.png
    try:
        ok,encoded=cv2.imencode(".png",overlay(decode_image(raw),frame.state))
        if not ok:raise ValueError("Не удалось создать разметку.")
        rendered=encoded.tobytes()
    except (ValueError,cv2.error) as exc:
        rendered=None;result["overlay_error"]=str(exc)
    files=[("frame",raw)]
    if rendered is not None:files.append(("overlay",rendered))
    needed=sum(len(data) for _,data in files)
    used=sum(p.stat().st_size for p in session.path.iterdir() if p.is_file())
    if (shutil.disk_usage(session.path).free-needed<min_free_mib*2**20
            or max_session_mib and used+needed>max_session_mib*2**20):
        result["images_skipped"]="disk_limit"
        return result
    for label,data in files:
        name=f"{session.status['attempted']:06d}-diagnostic-{frame.observation.observation_id}-{label}.png"
        path=session.path/name
        created=False
        try:
            with path.open("xb") as file:
                created=True;file.write(data);file.flush()
                os.fsync(file.fileno())
            result[label]=name
        except OSError as exc:
            if created:
                try:path.unlink(missing_ok=True)
                except OSError:pass
            result[label+"_error"]=str(exc)
    return result


def run_session(gateway,serial,package,policy,classifier,root,execute,steps,timeout,interval,min_confidence,
                gesture,max_age_s,save_frames,max_minutes=0,max_session_mib=256,min_free_mib=128,*,diagnostic_images=True,recovery=None):
    if steps<0 or steps>100000 or not 1<=timeout<=120 or not .1<=interval<=3 or not .60<=min_confidence<=1 or not 1<=max_age_s<=15 or not 0<=max_minutes<=100000 or not 0<=max_session_mib<=1000000 or not 0<=min_free_mib<=1000000:
        raise ValueError("Некорректные лимиты агента.")
    if isinstance(gateway,PinnedAdbGateway) and execute and recovery is None:
        raise RecoveryRequired("Для реального ввода обязателен барьер восстановления.")
    from ..experience.registry import capture_provenance
    provenance=capture_provenance(classifier,min_confidence,isinstance(gateway,PinnedAdbGateway))
    session=Session(root,serial,package,policy.identity,execute,save_frames,provenance=provenance,
                    transport_id=gateway.transport if isinstance(gateway,PinnedAdbGateway) else None)
    print(f"Сессия: {session.path.resolve()}",file=sys.stderr,flush=True)
    if policy.warning:print("Предупреждение: "+policy.warning,file=sys.stderr,flush=True)
    observer=Observer(gateway,serial,package,classifier,min_confidence)
    if isinstance(gateway,PinnedAdbGateway):gateway.cancelled=session.cancelled
    started=time.monotonic();prior=None
    reason="Лимит ходов.";stop_reason="step_limit";exit_code=0
    def check_disk():
        if shutil.disk_usage(session.path).free<min_free_mib*2**20:
            raise DiskLimit("Достигнут резерв свободного диска сессии.")
        if max_session_mib and sum(p.stat().st_size for p in session.path.iterdir() if p.is_file())>=max_session_mib*2**20:
            raise DiskLimit("Достигнут мягкий лимит размера сессии.")
    try:
        while steps==0 or session.status["confirmed"]<steps:
            if max_minutes and time.monotonic()-started>=max_minutes*60:
                reason="Лимит времени.";stop_reason="time_limit";break
            check_cancel(session.cancelled)
            check_disk()
            session.event("observe",phase="observing")
            before=prior or wait_for_state(observer,timeout,interval,min_confidence,session.cancelled)
            prior=None
            plan_start=time.monotonic_ns()
            plan=policy.plan(before.state,session.status["confirmed"],min_confidence,gesture)
            plan_ms=(time.monotonic_ns()-plan_start)/1e6
            session.event("plan",{"before":session.frame("before",before),"plan":plan,"diagnostics":diagnostics(before.state,min_confidence),"decision_ms":plan_ms},phase="planned",
                          score=before.state.score,plan=plan,last_diagnostics=diagnostics(before.state,min_confidence))
            print(f"G{policy.identity['generation']}: счёт {before.state.score}; уровень {before.state.current.level}; "
                  f"сброс ({plan['x']}, {plan['y']}), кандидатов {plan['safe_candidates']}.",file=sys.stderr,flush=True)
            if not execute:
                reason="Режим без ввода: один план.";stop_reason="dry_run";break
            # Новый кадр после вычисления политики. Ввод не повторяется при расхождении.
            recheck_start=time.monotonic_ns()
            final=observer.capture(time.monotonic()+timeout)
            ready(final.state,min_confidence)
            if not same_position(before.state,final.state,min_confidence) or not same_visual_region(before,final):raise UnsafeState("Позиция изменилась после планирования; ввод отменён.")
            check_cancel(session.cancelled)
            if max_minutes and time.monotonic()-started>=max_minutes*60:
                reason="Лимит времени.";stop_reason="time_limit";break
            check_disk()
            # Намерение на диске раньше отправки. Отсутствие результата — неопределённость, не повод повторить.
            if recovery is not None:recovery.arm(session,final.observation.observation_id)
            session.event("intent",{"before":session.frame("pre_input",final),"plan":plan,
                          "recheck_ms":(time.monotonic_ns()-recheck_start)/1e6},phase="sending",
                          attempted=session.status["attempted"]+1,input_sent=None,input_uncertain=True)
            receipt=gateway.drop(final.observation,package,plan["x"],plan["y"],start=plan["start"],max_age_s=max_age_s,cancelled=session.cancelled)
            session.event("submitted",{"timings_ms":receipt if isinstance(receipt,dict) else {}},phase="awaiting_result",submitted=session.status["submitted"]+1,input_sent=True)
            observer.reset()
            confirm_start=time.monotonic_ns()
            after=wait_for_state(observer,timeout,interval,min_confidence,session.cancelled,prior=final)
            session.event("confirmed",{"after":session.frame("after",after),"score_delta":after.state.score-final.state.score,
                          "confirmation_ms":(time.monotonic_ns()-confirm_start)/1e6},
                          phase="confirmed",confirmed=session.status["confirmed"]+1,score=after.state.score,input_uncertain=False)
            if recovery is not None:recovery.resolve(session.path,"confirmed",session.status["confirmed"])
            print(f"Подтверждён ход {session.status['confirmed']}; счёт {after.state.score}.",file=sys.stderr,flush=True)
            prior=after
    except KeyboardInterrupt:
        reason="Остановка Ctrl+C.";stop_reason="interrupted";exit_code=130
    except (StopRequested,AdbCancelled) as exc:
        reason=str(exc);stop_reason="stop_requested";exit_code=0
    except (ObservationTimeout,AdbDeadline) as exc:
        reason=str(exc);stop_reason="observation_timeout";exit_code=6
    except UnknownScreen as exc:
        reason=str(exc);stop_reason="unknown_screen";exit_code=7
    except ContradictoryTransition as exc:
        reason=str(exc);stop_reason="contradictory_transition";exit_code=5
    except DiskLimit as exc:
        reason=str(exc);stop_reason="disk_limit";exit_code=9
    except UnsafeState as exc:
        reason=str(exc);stop_reason="unsafe_state";exit_code=5
    except RecoveryRequired as exc:
        reason=str(exc);stop_reason="recovery_required";exit_code=8
    except DeviceError as exc:
        reason=str(exc);stop_reason="device_error";exit_code=3
    except CaptureError as exc:
        reason=str(exc);stop_reason="capture_error";exit_code=4
    except (ValueError,OSError,RuntimeError,cv2.error) as exc:
        reason=str(exc);stop_reason="internal_error";exit_code=1
    pending=False
    if recovery is not None:
        try:pending=bool(recovery.pending())
        except RecoveryRequired:pending=True
    # При блокировке до первого плана раньше не было кадра и даже счёта в журнале.
    last=getattr(observer,"latest",None)
    if isinstance(last,LiveFrame) and (exit_code!=0 or session.status["input_uncertain"] or pending):
        try:
            diagnostic=diagnostics(last.state,min_confidence)
            snapshot=diagnostic_frame(session,last,diagnostic_images,min_free_mib,max_session_mib)
            session.event("diagnostic",{"last":snapshot,"diagnostics":diagnostic,"reason":reason,"stop_reason":stop_reason},
                          score=last.state.score,last_diagnostics=diagnostic)
        except (OSError,ValueError,cv2.error) as exc:
            print("Не удалось сохранить диагностический кадр: "+str(exc),file=sys.stderr,flush=True)
    return session.stop(reason,stop_reason,exit_code,force_uncertain=pending)
