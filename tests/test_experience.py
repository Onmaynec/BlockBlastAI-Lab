"""Абстрактные фикстуры; физический телефон не подключается."""
from dataclasses import replace
from pathlib import Path
import hashlib
import importlib.util
import json
import tempfile
import unittest

import cv2
import numpy as np

from blockblast_ai_lab.agent.controller import LiveFrame
from blockblast_ai_lab.agent.policy import choose_plan
from blockblast_ai_lab.agent.session import Session
from blockblast_ai_lab.agent.state import to_policy_observation
from blockblast_ai_lab.core.contracts import FrameGeometry, Observation
from blockblast_ai_lab.experience.registry import import_session,review_session,approved,capture_provenance,parsed
from blockblast_ai_lab.experience.comparison import compare
from blockblast_ai_lab.vision.contracts import Fruit,GameState


MODEL={"generation":7,"sha256":"a"*64,"device":"cpu","action_bins":41}


def state():
    b={"x":30,"y":714,"width":870,"height":942,"rim_y":616,"danger_y":None}
    return GameState("fruit_merge_candidate",921,2048,b,(),Fruit(4,460,615,68,.99),
                     tuple(Fruit(k,x,345,28,.99) for k,x in zip((5,6,6),(602,672,742))),
                     score=440,record=500,score_confidence=.99,confidence=.99,stable=True,motion_stable=True,
                     anchor_confidence=.99,agent_stable=True,agent_queue_prefix=3,
                     profile_id="portrait-9x20",profile_version=1,content_rect=(0,0,921,2048))


def fixture(root,serial,marker,*,frames=True,uncertain=False,wrong=False):
    s=state()
    session=Session(root,serial,"org.example.test",MODEL,True,frames,
                    transport_id=None,provenance=capture_provenance(None,.6,False))
    def frame(s,n):
        img=np.zeros((2048,921,3),np.uint8)
        img[0,0]=(marker,n,123)
        png=cv2.imencode(".png",img)[1].tobytes()
        obs=replace(Observation.create(serial,FrameGeometry(921,2048),len(png),hashlib.sha256(png).hexdigest()),
                    monotonic_ns=n*1000000000)
        return LiveFrame(obs,s,png)
    f=frame(s,1);pre=frame(s,2)
    plan=choose_plan(s,to_policy_observation(s),[0.]*41,[1/41]*41,0.,"tap",MODEL)
    session.event("plan",{"before":session.frame("before",f),"plan":plan})
    session.event("intent",{"before":session.frame("pre_input",pre),"plan":plan},attempted=1,input_uncertain=True)
    session.event("submitted",submitted=1,input_sent=True)
    if not uncertain:
        after=replace(s,fruits=(Fruit(4,465,1580,68,.99),),current=Fruit(5,460,615,79,.99),
                      next_queue=tuple(Fruit(k,x,345,28,.99) for k,x in zip((6,6,4),(602,672,742))))
        session.event("confirmed",{"after":session.frame("after",frame(after,3)),"score_delta":10 if wrong else 0},confirmed=1,input_uncertain=False)
    session.stop("Тестовая фикстура")
    return session.path


def review(root,session,result,decision="accept"):
    path=session/"review-input.json"
    path.write_text(json.dumps({"schema_version":1,"session_id":result["session"],"session_sha256":result["sha256"],
                          "reviewer":"fixture-review","decisions":[{"attempt":1,"decision":decision}]}),encoding="utf-8")
    return review_session(root,path,session)


class ExperienceTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.registry=self.root/"registry"

    def test_import_review_and_duplicate(self):
        s=fixture(self.root,"test-phone-a",1)
        result=import_session(self.registry,s,"train","synthetic")
        self.assertEqual(result["counts"],{"confirmed":1})
        self.assertEqual(approved(self.registry,"synthetic","train")[0],[])
        self.assertEqual(review(self.registry,s,result)["accepted"],1)
        rows,counts,provenance=approved(self.registry,"synthetic","train")
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]["before"]["score"],440)
        self.assertEqual(rows[0]["action_index"],20)
        self.assertEqual(counts["approved"],1)
        self.assertEqual(len(provenance),1)
        self.assertEqual(approved(self.registry,"real")[0],[])
        with self.assertRaisesRegex(ValueError,"уже импортирован"):import_session(self.registry,s,"train","synthetic")
        with self.assertRaises(ValueError):review(self.registry,s,result)
        # Сырой serial и исходные пути не записываются в реестр.
        contents=(self.registry/("session-"+result["session"]+".json")).read_text(encoding="utf-8")
        self.assertNotIn("test-phone-a",contents)
        self.assertNotIn(str(s),contents)

    def test_reject_unverified_real_and_missing_frames(self):
        for i,source,frames in [(1,"real",True),(2,"synthetic",False)]:
            s=fixture(self.root,"phone-"+str(i),i,frames=frames)
            r=import_session(self.registry,s,"train",source)
            self.assertEqual(r["counts"],{"rejected":1})
            with self.assertRaises(ValueError):review(self.registry,s,r)

    def test_uncertain_and_bad_transition(self):
        s=fixture(self.root,"test-a",1,uncertain=True)
        self.assertEqual(import_session(self.registry,s,"train","synthetic")["counts"],{"uncertain":1})
        bad=fixture(self.root,"test-b",2,wrong=True)
        self.assertEqual(import_session(self.registry,bad,"train","synthetic")["counts"],{"rejected":1})
        self.assertFalse(approved(self.registry,"synthetic")[0])

    def test_frame_integrity_and_review_binding(self):
        s=fixture(self.root,"test-a",1)
        r=import_session(self.registry,s,"train","synthetic")
        frame=next(s.glob("*pre_input*.png"))
        frame.write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError,"PNG изменён"):review(self.registry,s,r)
        self.assertFalse(approved(self.registry,"synthetic")[0])
        s2=fixture(self.root,"test-b",2)
        next(s2.glob("*after*.png")).write_bytes(b"bad")
        self.assertEqual(import_session(self.registry,s2,"train","synthetic")["counts"],{"rejected":1})

    def test_leakage_and_registry_tamper(self):
        s=fixture(self.root,"same-device",1);r=import_session(self.registry,s,"train","synthetic")
        with self.assertRaisesRegex(ValueError,"разных split"):
            import_session(self.registry,fixture(self.root,"same-device",2),"test","synthetic")
        with self.assertRaisesRegex(ValueError,"Повтор кадров"):
            import_session(self.registry,fixture(self.root,"other-device",1),"test","synthetic")
        path=self.registry/("session-"+r["session"]+".json")
        payload=json.loads(path.read_text(encoding="utf-8"));payload["payload"]["source"]="real"
        path.write_text(json.dumps(payload),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"целостность"):approved(self.registry,"synthetic")

    def test_truncated_or_mismatched_events(self):
        s=fixture(self.root,"test-a",1)
        path=s/"events.jsonl";path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError,"оборван"):import_session(self.registry,s,"train","synthetic")
        s=fixture(self.root,"test-b",2)
        path=s/"status.json";v=json.loads(path.read_text(encoding="utf-8"));v["confirmed"]=0
        path.write_text(json.dumps(v),encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"расходятся"):import_session(self.registry,s,"train","synthetic")

    def prepare(self):
        for i,split in enumerate(("train","validation","test"),1):
            s=fixture(self.root,"device-"+str(i),i)
            r=import_session(self.registry,s,split,"synthetic")
            review(self.registry,s,r)

    def test_sim_comparison(self):
        self.prepare()
        result=compare(self.registry,"synthetic")
        self.assertEqual(result["baseline"]["compared"],1)
        self.assertEqual(result["geometry_calibrated"]["compared"],1)
        self.assertEqual(result["calibration"]["height_samples"],1)
        self.assertEqual(len(result["test_provenance"]),1)
        self.assertFalse(result["input_sent"])
        with self.assertRaises(ValueError):compare(self.registry,"real")

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Нужен PyTorch")
    def test_offline_adaptation_fork_and_test(self):
        import torch
        from blockblast_ai_lab.learning.trainer import Trainer,TrainConfig
        from blockblast_ai_lab.learning.model import ModelConfig
        from blockblast_ai_lab.learning.checkpoints import save_generation,load_checkpoint
        from blockblast_ai_lab.experience.adaptation import adapt,test_model
        torch.set_num_threads(1)
        self.prepare()
        base=self.root/"base";target=self.root/"adapted"
        trainer=Trainer(TrainConfig(batch_size=2),ModelConfig(width=16,heads=2,layers=1),torch.device("cpu"))
        manifest=save_generation(base,trainer,None)
        result=adapt(self.registry,base,1,target,"synthetic",torch.device("cpu"),epochs=1)
        self.assertEqual(result["validation_before"]["samples"],1)
        self.assertEqual(result["manifest"]["metrics"]["phase"],"offline_imitation")
        self.assertFalse(result["auto_promoted"])
        updated,_=load_checkpoint(target)
        unchanged,_=load_checkpoint(base)
        self.assertEqual(unchanged["sha256"],manifest["sha256"])
        self.assertEqual(updated["updates"],manifest["updates"])
        self.assertEqual(updated["bc_samples"],manifest["bc_samples"])
        self.assertNotEqual(updated["sha256"],manifest["sha256"])
        self.assertEqual(test_model(self.registry,target,1,"synthetic",torch.device("cpu"))["metrics"]["samples"],1)
        with self.assertRaises(ValueError):adapt(self.registry,base,1,target,"synthetic",torch.device("cpu"))

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Нужен PyTorch")
    def test_final_test_pin_and_seed_isolation(self):
        import torch
        from blockblast_ai_lab.learning.trainer import Trainer,TrainConfig
        from blockblast_ai_lab.learning.model import ModelConfig
        from blockblast_ai_lab.learning.checkpoints import save_generation
        from blockblast_ai_lab.learning.final_test import final_test,check_selection,check_training
        torch.set_num_threads(1)
        root=self.root/"train"
        trainer=Trainer(TrainConfig(seed=42),ModelConfig(width=16,heads=2,layers=1),torch.device("cpu"))
        manifest=save_generation(root,trainer,None)
        protocol={"seed":100,"episodes":2,"turns":2}
        report=final_test(root,trainer,manifest,protocol)
        self.assertEqual(report["purpose"],"final_held_out_simulation")
        self.assertEqual(len(report["neural_vs"]["heuristic"]["paired_mean_ci95"]),2)
        self.assertEqual(final_test(root,trainer,manifest,protocol),report)
        with self.assertRaises(ValueError):final_test(root,trainer,manifest,{**protocol,"seed":101})
        with self.assertRaises(ValueError):check_selection(root,protocol)
        with self.assertRaises(ValueError):check_training(root,trainer,future_episodes=60)

    def test_explicit_reject_not_trainable_and_cli_status(self):
        import contextlib,io
        from blockblast_ai_lab.cli import main
        session=fixture(self.root,"test-phone-a",1)
        result=import_session(self.registry,session,"train","synthetic")
        review(self.registry,session,result,"reject")
        rows,counts,_=approved(self.registry,"synthetic","train")
        self.assertEqual(rows,[])
        self.assertEqual(counts["review_rejected"],1)
        output=io.StringIO()
        with contextlib.redirect_stdout(output):
            code=main(["--data-dir",str(self.root/"data"),"--json","experience","status","--registry",str(self.registry),"--source","synthetic"])
        self.assertEqual(code,0)
        self.assertEqual(json.loads(output.getvalue())["splits"]["train"]["approved"],0)

    @unittest.skipUnless(importlib.util.find_spec("torch"),"Нужен PyTorch")
    def test_exploratory_seeds_cannot_be_final(self):
        import torch
        from blockblast_ai_lab.learning.trainer import Trainer,TrainConfig
        from blockblast_ai_lab.learning.model import ModelConfig
        from blockblast_ai_lab.learning.checkpoints import save_generation
        from blockblast_ai_lab.learning.final_test import final_test,record_exploratory
        torch.set_num_threads(1)
        root=self.root/"train"
        trainer=Trainer(TrainConfig(seed=42),ModelConfig(width=16,heads=2,layers=1),torch.device("cpu"))
        manifest=save_generation(root,trainer,None)
        record_exploratory(root,trainer,{"seed":100,"episodes":1,"turns":2})
        with self.assertRaisesRegex(ValueError,"исследованными seed"):
            final_test(root,trainer,manifest,{"seed":99,"episodes":2,"turns":2})
        self.assertFalse((root/"test-protocol.json").exists())

    def test_single_device_party_split_explicit_and_pinned(self):
        for i,split in enumerate(("train","validation","test"),1):
            s=fixture(self.root,"one-device",i)
            r=import_session(self.registry,s,split,"synthetic","party","party-"+str(i))
            review(self.registry,s,r)
        rows,_,_=approved(self.registry,"synthetic")
        self.assertEqual(len({r["device_group"] for r in rows}),1)
        self.assertEqual(len({r["split_group"] for r in rows}),3)
        with self.assertRaisesRegex(ValueError,"разных split"):
            import_session(self.registry,fixture(self.root,"one-device",4),"test","synthetic","party","party-1")
        with self.assertRaisesRegex(ValueError,"закреплён"):
            import_session(self.registry,fixture(self.root,"one-device",5),"test","synthetic")
