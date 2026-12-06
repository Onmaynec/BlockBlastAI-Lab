"""Регрессии ADB, наблюдения, модели, журнала и автомата ввода.
Ни один тест не подключается к физическому устройству.
"""
from dataclasses import replace
import contextlib
import hashlib
import importlib.util
import io
from itertools import count
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock,patch

import cv2
import numpy as np

from blockblast_ai_lab.core.config import Settings
from blockblast_ai_lab.core.contracts import FrameGeometry,Observation
from blockblast_ai_lab.core.errors import DeviceError,CaptureError
from blockblast_ai_lab.devices.adb import AdbGateway,Device,parse_foreground,parse_display_size
from blockblast_ai_lab.agent.controller import LiveFrame,Observer,inspect,run_session
from blockblast_ai_lab.agent.policy import choose_plan,Policy
from blockblast_ai_lab.agent.session import read_status,request_stop
from blockblast_ai_lab.agent.state import UnsafeState,ready,same_position,to_policy_observation,outcome,frame_checks,diagnostics
from blockblast_ai_lab.vision.contracts import Fruit,GameState
from blockblast_ai_lab.cli import main
from test_vision import scene


def fruit(rank,x=460,y=615,r=68):
    return Fruit(rank,x,y,r,.95)


def state():
    return GameState("fruit_merge_candidate",921,2048,{"x":30,"y":714,"width":869,"height":942,"rim_y":616,"danger_y":None},
                     (),fruit(4),tuple(fruit(l,602+i*70,345,28) for i,l in enumerate((5,6,6))),
                     440,32240,.95,.95,.95,True,(),motion_stable=True)


def next_state(s):
    next_q=[f.level for f in s.next_queue[1:]]+[4]
    fruits=(*s.fruits,fruit(s.current.level,180+len(s.fruits)*220,1510,68))
    return replace(s,current=fruit(s.next_queue[0].level),next_queue=tuple(fruit(l,602+i*70,345,28) for i,l in enumerate(next_q)),
                   fruits=fruits,score=s.score+10)


def png_for(s):
    # Абстрактная тестовая картинка, не ассеты игры.
    img=np.zeros((s.height,s.width,3),np.uint8)
    return cv2.imencode(".png",img)[1].tobytes()


def live(s,png=None):
    png=png if png is not None else png_for(s)
    return LiveFrame(Observation.create("phone",FrameGeometry(s.width,s.height),len(png),hashlib.sha256(png).hexdigest()),s,png)


class ReliabilityTests(unittest.TestCase):
    def weak_tail(self):
        s=state()
        return replace(s,anchor_confidence=.93,confidence=.50,stable=False,agent_stable=True,
                       warnings=("Есть объекты с низкой оценкой уверенности.",),
                       next_queue=(*s.next_queue[:2],replace(s.next_queue[2],confidence=.50)))

    def test_tail_prefix_does_not_invent_slots(self):
        s=self.weak_tail()
        self.assertEqual(to_policy_observation(s)["next_queue"],[5,6])
        self.assertEqual(diagnostics(s)["trusted_queue"],2)
        self.assertIn("очередь #3",diagnostics(s)["low_objects"][0])
        for bad in (replace(s,next_queue=s.next_queue[1:]),
                    replace(s,next_queue=(replace(s.next_queue[0],confidence=.50),*s.next_queue[1:])),
                    replace(s,agent_stable=False),
                    replace(s,warnings=(*s.warnings,"Неоднозначные компоненты внутри поля: 1.")),
                    replace(s,current=replace(s.current,confidence=.50)),
                    replace(s,anchor_confidence=.50)):
            with self.assertRaises(UnsafeState):ready(bad)
        gap=replace(s,next_queue=(s.next_queue[0],replace(s.next_queue[2],confidence=.95)))
        self.assertEqual(to_policy_observation(gap)["next_queue"],[5])

    def test_circle_evidence_and_no_confidence_inflation(self):
        s=self.weak_tail()
        f=replace(fruit(4,160,1510,68),confidence=.50,evidence_kind="circle",
                  class_confidence=.78,class_margin=.55,geometry_support=.50)
        s=replace(s,fruits=(f,))
        self.assertEqual(frame_checks(s)["corroborated_board"],[1])
        self.assertEqual(s.fruits[0].confidence,.50)
        for bad in (replace(f,class_margin=.05),replace(f,geometry_support=.45),
                    replace(f,radius=105),replace(f,evidence_kind="contour"),
                    replace(f,class_confidence=.70)):
            with self.assertRaisesRegex(UnsafeState,"фрукт поля"):ready(replace(s,fruits=(bad,)))
        with self.assertRaises(UnsafeState):ready(s,.65)

    def test_three_frames_and_queue_consensus(self):
        s=self.weak_tail()
        frames=[replace(s,next_queue=(s.next_queue[0],replace(s.next_queue[1],level=7),s.next_queue[2])),
                s,s,s]
        gateway=Mock()
        gateway.foreground_package.return_value="org.example.test"
        png=png_for(s)
        ticks=count(1)
        def capture(serial):
            f=live(s,png)
            return replace(f.observation,monotonic_ns=next(ticks)*100_000_000),f.png
        gateway.capture.side_effect=capture
        observer=Observer(gateway,"phone","org.example.test")
        with patch("blockblast_ai_lab.agent.controller.analyze",side_effect=frames):
            self.assertFalse(observer.capture().state.agent_stable)
            self.assertFalse(observer.capture().state.agent_stable)
            third=observer.capture().state
            self.assertTrue(third.agent_stable)
            self.assertFalse(third.stable)
            self.assertEqual(to_policy_observation(third)["next_queue"],[5])
            self.assertEqual(to_policy_observation(observer.capture().state)["next_queue"],[5,6])
        observer.reset()
        with patch("blockblast_ai_lab.agent.controller.analyze",return_value=s):
            self.assertFalse(observer.capture().state.agent_stable)
        gateway.drop.assert_not_called()

    def test_duplicate_timestamp_resets_consensus(self):
        s=self.weak_tail();png=png_for(s)
        gateway=Mock();gateway.foreground_package.return_value="org.example.test"
        ticks=iter([1,2,2,3,4,3])
        def capture(serial):
            f=live(s,png)
            return replace(f.observation,monotonic_ns=next(ticks)*100_000_000),f.png
        gateway.capture.side_effect=capture
        observer=Observer(gateway,"phone","org.example.test")
        with patch("blockblast_ai_lab.agent.controller.analyze",return_value=s):
            for _ in range(4):self.assertFalse(observer.capture().state.agent_stable)
            self.assertTrue(observer.capture().state.agent_stable)
            with self.assertRaises(CaptureError):observer.capture()
        gateway.drop.assert_not_called()

    def test_long_capture_gap_resets_agent_consensus(self):
        s=self.weak_tail();png=png_for(s)
        gateway=Mock();gateway.foreground_package.return_value="org.example.test"
        ticks=iter([1,2,3,8,9,10])
        def capture(serial):
            f=live(s,png)
            return replace(f.observation,monotonic_ns=next(ticks)*1_000_000_000),f.png
        gateway.capture.side_effect=capture
        observer=Observer(gateway,"phone","org.example.test")
        with patch("blockblast_ai_lab.agent.controller.analyze",return_value=s):
            self.assertEqual([observer.capture().state.agent_stable for _ in range(6)],
                             [False,False,True,False,False,True])

    def test_blocked_inspection_saves_actual_frame(self):
        s=self.weak_tail()
        s=replace(s,current=replace(s.current,confidence=.50))
        gateway=Mock()
        gateway.connect.return_value=Device("phone","device",{})
        gateway.foreground_package.return_value="org.example.test"
        png=png_for(s)
        ticks=count(1)
        def capture(serial):
            f=live(s,png)
            return replace(f.observation,monotonic_ns=next(ticks)*100_000_000),f.png
        gateway.capture.side_effect=capture
        with tempfile.TemporaryDirectory() as temp,patch("blockblast_ai_lab.agent.controller.analyze",return_value=s):
            frame=Path(temp)/"frame.png";overlay=Path(temp)/"overlay.png"
            result=inspect(gateway,"phone",None,.10,.01,.60,frame,overlay)
            self.assertFalse(result["ready"])
            self.assertIn("текущий фрукт",result["reason"])
            self.assertEqual(frame.read_bytes(),png)
            self.assertTrue(overlay.is_file())
            with self.assertRaises(ValueError):inspect(gateway,"phone",None,.10,.01,.60,frame,overlay)
        gateway.drop.assert_not_called()

    def test_prefix_recheck_and_outcome(self):
        s=self.weak_tail()
        a=next_state(s)
        a=replace(a,next_queue=(a.next_queue[0],replace(a.next_queue[1],confidence=.5),a.next_queue[2]))
        self.assertEqual(outcome(s,a),"confirmed")
        self.assertEqual(outcome(s,replace(a,current=fruit(11))),"contradiction")
        self.assertFalse(same_position(s,replace(s,next_queue=(s.next_queue[0],replace(s.next_queue[1],confidence=.5),s.next_queue[2]))))


class InputTests(unittest.TestCase):
    def test_foreground_and_size(self):
        dump="mCurrentFocus=Window{abc u0 org.example.test/.Main}\nmFocusedApp=ActivityRecord{abc u0 org.example.test/.Main t1}"
        self.assertEqual(parse_foreground(dump),"org.example.test")
        for text in ("mCurrentFocus=null",dump+"\nmCurrentFocus=Window{d u0 org.example.other/.Main}",dump.replace("mFocusedApp=ActivityRecord{abc u0 org.example.test","mFocusedApp=ActivityRecord{abc u0 org.example.other")):
            with self.subTest(text=text),self.assertRaises(DeviceError):parse_foreground(text)
        self.assertEqual(parse_display_size("Physical size: 1080x2400\nOverride size: 921x2048"),FrameGeometry(921,2048))
        with self.assertRaises(DeviceError):parse_display_size("invalid")

    def test_single_drop_and_guards(self):
        gateway=AdbGateway(Settings(Path("unused")))
        obs=live(state()).observation
        with patch.object(gateway,"connect"),patch.object(gateway,"display_geometry",return_value=obs.geometry) as geometry,patch.object(gateway,"foreground_package",return_value="org.example.test") as focus,patch.object(gateway,"_run") as send:
            gateway.drop(obs,"org.example.test",200,740)
            send.assert_called_once_with("-s","phone","shell","input","touchscreen","tap","200","740")
            send.reset_mock()
            gateway.drop(obs,"org.example.test",200,615,start=(460,615))
            send.assert_called_once_with("-s","phone","shell","input","touchscreen","swipe","460","615","200","615","220")
            send.reset_mock()
            for observation,package,x,y,cancelled in [(replace(obs,monotonic_ns=0),"org.example.test",200,740,lambda:False),
                      (obs,"org.example.test",921,740,lambda:False),(obs,"org.example.test",200,740,lambda:True),
                      (obs,"org.example.other",200,740,lambda:False)]:
                with self.assertRaises(DeviceError):gateway.drop(observation,package,x,y,cancelled=cancelled)
            send.assert_not_called()
            geometry.return_value=FrameGeometry(1080,2400)
            with self.assertRaises(DeviceError):gateway.drop(obs,"org.example.test",200,740)
            send.assert_not_called()

    def test_no_retry_on_adb_error(self):
        gateway=AdbGateway(Settings(Path("unused")));obs=live(state()).observation
        with patch.object(gateway,"connect"),patch.object(gateway,"display_geometry",return_value=obs.geometry),patch.object(gateway,"foreground_package",return_value="org.example.test"),patch.object(gateway,"_run",side_effect=DeviceError("timeout")) as send:
            with self.assertRaises(DeviceError):gateway.drop(obs,"org.example.test",200,740)
            send.assert_called_once()


class StateTests(unittest.TestCase):
    def test_normalization_and_guards(self):
        s=state();obs=to_policy_observation(s)
        self.assertAlmostEqual(obs["current_radius"],68/869)
        self.assertAlmostEqual(obs["height"],942/869)
        self.assertEqual(obs["current"],4)
        for bad in (replace(s,stable=False),replace(s,warnings=("неизвестно",)),replace(s,score=None),
                    replace(s,current=replace(s.current,confidence=.5)),replace(s,screen="unknown"),
                    replace(s,fruits=(fruit(4,180,700),)),replace(s,confidence=float("nan"))):
            with self.assertRaises(UnsafeState):ready(bad)
        self.assertTrue(same_position(s,s))
        self.assertFalse(same_position(s,replace(s,current=fruit(4,600,615))))

    def test_risk_filter_and_postcondition(self):
        s=replace(state(),fruits=(fruit(11,460,800,227),))
        obs=to_policy_observation(s)
        logits=[0.,1.,100.,1.,0.];p=choose_plan(s,obs,logits,[.01,.01,.96,.01,.01],1.,"tap",{})
        self.assertNotEqual(p["action_index"],2)
        self.assertGreaterEqual(p["x"],s.board["x"]+68+4)
        self.assertLessEqual(p["x"],s.board["x"]+s.board["width"]-68-4)
        s=state();a=next_state(s)
        self.assertEqual(outcome(s,s),"pending")
        self.assertEqual(outcome(s,a),"confirmed")
        self.assertEqual(outcome(s,replace(a,current=fruit(9))),"contradiction")
        self.assertEqual(outcome(s,replace(a,score=0)),"contradiction")
        self.assertEqual(outcome(s,replace(a,fruits=())),"contradiction")

    def test_record_optional_for_agent_not_score(self):
        s=state()
        missing=replace(s,record=None,record_confidence=0.,warnings=("Рекорд не удалось надёжно прочитать.",))
        self.assertEqual(ready(missing),s.board)
        self.assertTrue(same_position(s,missing))
        with self.assertRaises(UnsafeState):ready(replace(missing,score=None))
        self.assertFalse(same_position(s,replace(missing,score=s.score+1)))

    def test_outcome_rejects_split_with_equal_mass(self):
        s=state();a=next_state(s)
        split=replace(a,fruits=(fruit(3,180,1510,52),fruit(3,400,1510,52)),score=s.score)
        self.assertEqual(ready(split),s.board)
        self.assertEqual(outcome(s,split),"contradiction")
        self.assertEqual(outcome(s,replace(a,fruits=())),"contradiction")
        self.assertEqual(outcome(s,replace(a,score=s.score)),"confirmed")

    def test_outcome_accepts_directed_chain_only_with_score_evidence(self):
        s=replace(state(),fruits=(fruit(4,180,1510,68),fruit(5,400,1510,79)))
        a=replace(next_state(s),fruits=(fruit(6,250,1510,102),),score=s.score+20)
        self.assertEqual(outcome(s,a),"confirmed")
        self.assertEqual(outcome(s,replace(a,score=s.score)),"pending")
        self.assertEqual(outcome(s,replace(a,score=s.score-1)),"contradiction")
        # Младший объект не может появиться за счёт дробления старшего.
        self.assertEqual(outcome(s,replace(a,fruits=(fruit(3,200,1510,52),fruit(3,320,1510,52),fruit(5,470,1510,79),fruit(4,620,1510,68)))),"contradiction")

    def test_outcome_max_rank_disappearance_not_accepted(self):
        s=replace(state(),current=fruit(11,460,615,227),fruits=(fruit(11,240,1400,227),))
        a=replace(next_state(s),fruits=())
        self.assertEqual(outcome(s,a),"contradiction")

    def test_actual_synthetic_vision_inspection(self):
        gateway=Mock();gateway.connect.return_value=Device("phone","device",{})
        gateway.foreground_package.return_value="org.example.test"
        png=cv2.imencode(".png",scene(False))[1].tobytes()
        gateway.capture.side_effect=lambda serial:(Observation.create(serial,FrameGeometry(921,2048),len(png),hashlib.sha256(png).hexdigest()),png)
        result=inspect(gateway,"phone",None,5,.1,.60)
        self.assertTrue(result["ready"])
        self.assertGreaterEqual(gateway.capture.call_count,3)
        gateway.drop.assert_not_called()


class ControllerTests(unittest.TestCase):
    def run_frames(self,root,states,*,execute=True,steps=1,send_error=None):
        gateway=Mock();gateway.drop.side_effect=send_error
        policy=Mock();policy.identity={"generation":27,"sha256":"test","device":"cpu"};policy.warning=None
        policy.plan.side_effect=lambda s,t,c,g:choose_plan(s,to_policy_observation(s,t,c),[1.,2.,3.,1.,0.],[.1,.2,.4,.2,.1],1.,g,policy.identity)
        with patch("blockblast_ai_lab.agent.controller.Observer") as observer,contextlib.redirect_stderr(io.StringIO()):
            observer.return_value.capture.side_effect=[live(s) for s in states]
            result=run_session(gateway,"phone","org.example.test",policy,None,root,execute,steps,1,.1,.6,"tap",5,False)
        return result,gateway

    def test_two_confirmed_drops_and_journal(self):
        s=state();a=next_state(s);b=next_state(a)
        with tempfile.TemporaryDirectory() as temp:
            result,gateway=self.run_frames(Path(temp),[s,s,a,a,b],steps=2)
            self.assertEqual((result["attempted"],result["submitted"],result["confirmed"]),(2,2,2))
            self.assertEqual(gateway.drop.call_count,2);self.assertFalse(result["input_uncertain"])
            path=Path(result["session"])
            events=[json.loads(line) for line in (path/"events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([e["kind"] for e in events if e["kind"] in ("intent","submitted","confirmed")],["intent","submitted","confirmed"]*2)
            self.assertEqual(read_status(path),result)
            self.assertFalse(request_stop(path)["stop_requested"])

    def test_dry_run_and_stale_state(self):
        with tempfile.TemporaryDirectory() as temp:
            s=state();root=Path(temp)
            result,gateway=self.run_frames(root,[s],execute=False)
            self.assertEqual(result["attempted"],0);gateway.drop.assert_not_called()
            result,gateway=self.run_frames(root,[s,replace(s,current=fruit(4,650,615))])
            self.assertEqual(result["attempted"],0);self.assertIn("изменилась",result["reason"]);gateway.drop.assert_not_called()

    def test_unknown_after_input_and_timeout_no_retry(self):
        with tempfile.TemporaryDirectory() as temp:
            s=state();root=Path(temp)
            result,gateway=self.run_frames(root,[s,s,replace(s,screen="unknown")],steps=2)
            self.assertEqual(result["confirmed"],0)
            self.assertTrue(result["input_uncertain"]);self.assertEqual(gateway.drop.call_count,1)
            result,gateway=self.run_frames(root,[s,s],steps=2,send_error=DeviceError("Таймаут ADB"))
            self.assertTrue(result["input_uncertain"]);self.assertIsNone(result["input_sent"])
            self.assertEqual(gateway.drop.call_count,1)
            result,gateway=self.run_frames(root,[s,s,replace(next_state(s),current=fruit(11))],steps=2)
            self.assertIn("противоречит",result["reason"]);self.assertEqual(gateway.drop.call_count,1)

    def test_visual_change_cancels_and_disk_limit(self):
        from blockblast_ai_lab.agent.controller import same_visual_region
        s=state()
        a=live(s)
        image=np.zeros((2048,921,3),np.uint8)
        image[400:1000,100:800]=255
        b=live(s,cv2.imencode(".png",image)[1].tobytes())
        self.assertFalse(same_visual_region(a,b))
        with tempfile.TemporaryDirectory() as temp:
            gateway=Mock();policy=Mock();policy.identity={"generation":1};policy.warning=None
            with contextlib.redirect_stderr(io.StringIO()):
                result=run_session(gateway,"phone","org.example.test",policy,None,Path(temp),True,1,1,.1,.6,"tap",5,False,min_free_mib=1000000)
            self.assertIn("резерв",result["reason"]);gateway.drop.assert_not_called()

    def test_stop_request_marker(self):
        from blockblast_ai_lab.agent.session import Session
        with tempfile.TemporaryDirectory() as temp:
            session=Session(Path(temp),"phone","org.example.test",{"generation":1},True,False)
            self.assertFalse(session.cancelled())
            self.assertTrue(request_stop(session.path)["stop_requested"])
            self.assertTrue(session.cancelled())
            session.stop("Остановка")
            self.assertFalse(request_stop(session.path)["stop_requested"])

    def test_structured_exit_codes_and_cli(self):
        s=state()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            result,_=self.run_frames(root,[s],execute=False)
            self.assertEqual((result["stop_reason"],result["exit_code"]),("dry_run",0))
            result,_=self.run_frames(root,[replace(s,screen="unknown")])
            self.assertEqual((result["stop_reason"],result["exit_code"]),("unknown_screen",7))
            result,_=self.run_frames(root,[s,s,replace(s,screen="unknown")])
            self.assertEqual((result["stop_reason"],result["exit_code"]),("unknown_screen",8))
            with patch("blockblast_ai_lab.cli.dispatch",return_value={"kind":"session",**result}),contextlib.redirect_stdout(io.StringIO()):
                code=main(["--data-dir",temp,"--json","agent","run","--run-dir",temp])
            self.assertEqual(code,8)
            result,_=self.run_frames(root,[s,s],send_error=DeviceError("Ошибка ADB"))
            self.assertEqual((result["stop_reason"],result["exit_code"]),("device_error",8))

    def test_timeout_cancel_and_device_before_input(self):
        from blockblast_ai_lab.agent.state import ObservationTimeout,StopRequested
        with tempfile.TemporaryDirectory() as temp:
            gateway=Mock();policy=Mock();policy.identity={"generation":1};policy.warning=None
            for error,reason,code in [(ObservationTimeout("таймаут"),"observation_timeout",6),
                                      (StopRequested("остановка"),"stop_requested",0),
                                      (DeviceError("ADB"),"device_error",3),
                                      (KeyboardInterrupt(),"interrupted",130)]:
                with patch("blockblast_ai_lab.agent.controller.wait_for_state",side_effect=error),contextlib.redirect_stderr(io.StringIO()):
                    result=run_session(gateway,"phone","org.example.test",policy,None,Path(temp),True,1,1,.1,.6,"tap",5,False)
                self.assertEqual((result["stop_reason"],result["exit_code"]),(reason,code))
            gateway.drop.assert_not_called()

    def test_diagnostic_images_default_optout_and_disk_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);gateway=Mock();policy=Mock();policy.identity={"generation":1};policy.warning=None
            frame=live(replace(state(),screen="unknown"))
            for images,free,expected in [(True,0,None),(False,0,"disabled"),(True,1,"disk_limit")]:
                with patch("blockblast_ai_lab.agent.controller.Observer") as observer,contextlib.redirect_stderr(io.StringIO()):
                    observer.return_value.capture.return_value=frame
                    observer.return_value.latest=frame
                    # При проверке перед ходом место есть; перед PNG резерв уже недоступен.
                    from collections import namedtuple
                    Disk=namedtuple("Disk","total used free")
                    with patch("blockblast_ai_lab.agent.controller.shutil.disk_usage",side_effect=[Disk(10**9,0,10**9),Disk(10**9,0,0)] if free else None,return_value=Disk(10**9,0,10**9)):
                        result=run_session(gateway,"phone","org.example.test",policy,None,root,True,1,1,.1,.6,"tap",5,False,min_free_mib=free,diagnostic_images=images)
                path=Path(result["session"])
                events=[json.loads(line) for line in (path/"events.jsonl").read_text(encoding="utf-8").splitlines()]
                diagnostic=next(e["details"]["last"] for e in events if e["kind"]=="diagnostic")
                if expected:
                    self.assertEqual(diagnostic["images_skipped"],expected)
                    self.assertFalse(list(path.glob("*.png")))
                else:
                    self.assertEqual((path/diagnostic["frame"]).read_bytes(),frame.png)
                    self.assertTrue((path/diagnostic["overlay"]).is_file())
            gateway.drop.assert_not_called()

    def test_cli_execute_requires_package_before_adb(self):
        with tempfile.TemporaryDirectory() as temp,patch("blockblast_ai_lab.cli.AdbGateway") as gateway,contextlib.redirect_stderr(io.StringIO()):
            code=main(["--data-dir",temp,"agent","run","--run-dir",temp,"--execute"])
            self.assertEqual(code,2);gateway.return_value.connect.assert_not_called()


@unittest.skipUnless(importlib.util.find_spec("torch") is not None,"PyTorch не установлен.")
class PolicyTests(unittest.TestCase):
    def test_frozen_model_from_checkpoint(self):
        import torch
        from blockblast_ai_lab.learning.trainer import Trainer,TrainConfig
        from blockblast_ai_lab.learning.model import ModelConfig
        from blockblast_ai_lab.learning.checkpoints import save_generation,run_lock
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);torch.set_num_threads(1)
            trainer=Trainer(TrainConfig(rollout_steps=8,batch_size=4,epochs=1),ModelConfig(),torch.device("cpu"))
            trainer.ppo()
            with run_lock(root):m=save_generation(root,trainer,None)
            policy=Policy(root,"latest","cpu",1)
            decision=policy.plan(state(),0,.60,"tap")
            self.assertEqual(decision["model"]["sha256"],m["sha256"])
            self.assertEqual(decision["model"]["generation"],1)
            self.assertFalse(policy.model.training)
            self.assertTrue(0<=decision["action_index"]<41)
            self.assertEqual(policy.plan(state(),0,.60,"tap"),decision)

    def test_cli_real_vision_model_and_mocked_drop(self):
        import torch
        from blockblast_ai_lab.learning.trainer import Trainer,TrainConfig
        from blockblast_ai_lab.learning.model import ModelConfig
        from blockblast_ai_lab.learning.checkpoints import save_generation,run_lock
        from test_vision import circle
        with tempfile.TemporaryDirectory() as temp,patch("blockblast_ai_lab.cli.AdbGateway") as gateway,patch("blockblast_ai_lab.core.locks.Path.home",return_value=Path(temp)):
            root=Path(temp);run_dir=root/"train";torch.set_num_threads(1)
            t=Trainer(TrainConfig(rollout_steps=8,batch_size=4,epochs=1),ModelConfig(),torch.device("cpu"))
            with run_lock(run_dir):m=save_generation(run_dir,t,None)
            before=scene(False);after=scene(False)
            for x,level in zip([602,682,749,817,884],[4,5,5,5,4]):circle(after,x,345,28,level)
            circle(after,160,1510,68,4)
            pngs=[cv2.imencode(".png",img)[1].tobytes() for img in (before,after)]
            gw=gateway.return_value;gw.connect.return_value=Device("phone","device",{"transport_id":"7"})
            gw.pinned.return_value=gw
            gw.foreground_package.return_value="org.example.test"
            ticks=count(1)
            def capture(serial):
                png=pngs[int(gw.drop.call_count>0)]
                obs=Observation.create(serial,FrameGeometry(921,2048),len(png),hashlib.sha256(png).hexdigest())
                return replace(obs,monotonic_ns=next(ticks)*100_000_000),png
            gw.capture.side_effect=capture
            args=["--data-dir",temp,"--json","agent","run","--run-dir",str(run_dir),"--device","cpu","--threads","1","--wait","6","--interval",".1",
                  "--session-dir",str(root/"sessions"),"--package","org.example.test","--execute","--steps","1","--save-frames"]
            out=io.StringIO()
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(io.StringIO()):
                code=main(args)
            self.assertEqual(code,0)
            result=json.loads(out.getvalue())
            self.assertEqual(result["confirmed"],1,result)
            self.assertEqual(result["model"]["sha256"],m["sha256"])
            self.assertEqual(len(list(Path(result["session"]).glob("*.png"))),3)
            gw.drop.assert_called_once()
            self.assertEqual(hashlib.sha256((run_dir/m["checkpoint"]).read_bytes()).hexdigest(),m["sha256"])
