"""Состояния агента: наблюдение → план → перепроверка → ввод → подтверждение."""
from dataclasses import dataclass
import sys
import shutil
import time

from ..core.errors import CaptureError,DeviceError
from ..vision.detector import analyze,decode_image
import cv2
import numpy as np
from ..vision.tracker import Tracker
from .state import UnsafeState,ready,same_position,outcome
from .session import Session


@dataclass(frozen=True)
class LiveFrame:
    observation: object
    state: object
    png: bytes


class Observer:
    def __init__(self,gateway,serial,package,classifier=None):
        self.gateway=gateway;self.serial=serial;self.package=package
        self.classifier=classifier;self.tracker=Tracker()

    def reset(self):
        self.tracker=Tracker()

    def capture(self):
        if self.gateway.foreground_package(self.serial)!=self.package:
            raise DeviceError("Активное приложение сменилось; агент остановлен.")
        obs,png=self.gateway.capture(self.serial)
        if obs.serial!=self.serial:
            raise DeviceError("Кадр получен от другого устройства.")
        state=analyze(decode_image(png),self.classifier)
        if (state.width,state.height)!=(obs.geometry.width,obs.geometry.height):
            raise CaptureError("Размер распознанного кадра не совпадает с PNG.")
        state=self.tracker.update(state,obs.monotonic_ns/1e9)
        return LiveFrame(obs,state,png)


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
    if cancelled():raise UnsafeState("Остановка запрошена пользователем.")


def wait_for_state(observer,timeout,interval,min_confidence,cancelled,prior=None):
    """После действия требуются новые стабильные кадры + доказательства перехода."""
    deadline=time.monotonic()+timeout
    reason="Состояние не подтверждено."
    while time.monotonic()<deadline:
        check_cancel(cancelled)
        frame=observer.capture()
        if frame.state.screen!="fruit_merge_candidate":
            raise UnsafeState("Неизвестный экран (включая возможное окончание партии или рекламу).")
        try:
            ready(frame.state,min_confidence)
        except UnsafeState as exc:
            reason=str(exc)
        else:
            if prior is None:return frame
            flag=outcome(prior.state,frame.state)
            if flag=="confirmed":return frame
            if flag=="contradiction":raise UnsafeState("Наблюдаемый переход противоречит счёту, геометрии или очереди.")
            reason="Изменение поля и очереди не подтверждено."
        time.sleep(min(interval,max(0.,deadline-time.monotonic())))
    raise UnsafeState("Таймаут ожидания: "+reason)


def inspect(gateway,serial,classifier,timeout,interval,min_confidence):
    device=gateway.connect(serial)
    package=gateway.foreground_package(device.serial)
    observer=Observer(gateway,device.serial,package,classifier)
    # Отдаём даже неподтверждённое наблюдение, но не разрешаем действия.
    last=None
    deadline=time.monotonic()+timeout;reason="Состояние не подтверждено."
    while time.monotonic()<deadline:
        last=observer.capture()
        try:
            ready(last.state,min_confidence);reason=None;break
        except UnsafeState as exc:reason=str(exc)
        if last.state.screen!="fruit_merge_candidate":break
        time.sleep(interval)
    if last is None:raise UnsafeState("Не получен кадр.")
    return {"kind":"inspect","serial":device.serial,"package":package,"ready":reason is None,
            "reason":reason,"observation":last.observation.to_dict(),"game_state":last.state.to_dict(),"input_sent":False}


def run_session(gateway,serial,package,policy,classifier,root,execute,steps,timeout,interval,min_confidence,
                gesture,max_age_s,save_frames,max_minutes=0,max_session_mib=256,min_free_mib=128):
    if steps<0 or steps>100000 or not 1<=timeout<=120 or not .1<=interval<=3 or not .60<=min_confidence<=1 or not 1<=max_age_s<=15 or not 0<=max_minutes<=100000 or not 0<=max_session_mib<=1000000 or not 0<=min_free_mib<=1000000:
        raise ValueError("Некорректные лимиты агента.")
    session=Session(root,serial,package,policy.identity,execute,save_frames)
    print(f"Сессия: {session.path.resolve()}",file=sys.stderr,flush=True)
    if policy.warning:print("Предупреждение: "+policy.warning,file=sys.stderr,flush=True)
    observer=Observer(gateway,serial,package,classifier)
    started=time.monotonic();prior=None
    reason="Лимит ходов."
    def check_disk():
        if shutil.disk_usage(session.path).free<min_free_mib*2**20:
            raise UnsafeState("Достигнут резерв свободного диска сессии.")
        if max_session_mib and sum(p.stat().st_size for p in session.path.iterdir() if p.is_file())>=max_session_mib*2**20:
            raise UnsafeState("Достигнут мягкий лимит размера сессии.")
    try:
        while steps==0 or session.status["confirmed"]<steps:
            if max_minutes and time.monotonic()-started>=max_minutes*60:
                reason="Лимит времени.";break
            check_cancel(session.cancelled)
            check_disk()
            session.event("observe",phase="observing")
            before=prior or wait_for_state(observer,timeout,interval,min_confidence,session.cancelled)
            prior=None
            plan=policy.plan(before.state,session.status["confirmed"],min_confidence,gesture)
            session.event("plan",{"before":session.frame("before",before),"plan":plan},phase="planned",
                          score=before.state.score,plan=plan)
            print(f"G{policy.identity['generation']}: счёт {before.state.score}; уровень {before.state.current.level}; "
                  f"сброс ({plan['x']}, {plan['y']}), кандидатов {plan['safe_candidates']}.",file=sys.stderr,flush=True)
            if not execute:
                reason="Режим без ввода: один план.";break
            # Новый кадр после вычисления политики. Ввод не повторяется при расхождении.
            final=observer.capture()
            ready(final.state,min_confidence)
            if not same_position(before.state,final.state) or not same_visual_region(before,final):raise UnsafeState("Позиция изменилась после планирования; ввод отменён.")
            check_cancel(session.cancelled)
            if max_minutes and time.monotonic()-started>=max_minutes*60:
                reason="Лимит времени.";break
            check_disk()
            # Намерение на диске раньше отправки. Отсутствие результата — неопределённость, не повод повторить.
            session.event("intent",{"before":session.frame("pre_input",final),"plan":plan},phase="sending",
                          attempted=session.status["attempted"]+1,input_sent=None,input_uncertain=True)
            gateway.drop(final.observation,package,plan["x"],plan["y"],start=plan["start"],max_age_s=max_age_s,cancelled=session.cancelled)
            session.event("submitted",phase="awaiting_result",submitted=session.status["submitted"]+1,input_sent=True)
            observer.reset()
            after=wait_for_state(observer,timeout,interval,min_confidence,session.cancelled,prior=final)
            session.event("confirmed",{"after":session.frame("after",after),"score_delta":after.state.score-final.state.score},
                          phase="confirmed",confirmed=session.status["confirmed"]+1,score=after.state.score,input_uncertain=False)
            print(f"Подтверждён ход {session.status['confirmed']}; счёт {after.state.score}.",file=sys.stderr,flush=True)
            prior=after
    except KeyboardInterrupt:
        reason="Остановка Ctrl+C."
    except (DeviceError,CaptureError,ValueError,OSError,RuntimeError) as exc:
        reason=str(exc)
    return session.stop(reason)
