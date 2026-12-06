"""Искусственные геометрические фикстуры, без игровых изображений."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from unittest.mock import Mock, patch

import cv2
import numpy as np
from blockblast_ai_lab.cli import main
from blockblast_ai_lab.core.contracts import FrameGeometry, Observation
from blockblast_ai_lab.vision.classifier import PALETTE, TinyMLP, bootstrap
from blockblast_ai_lab.vision.contracts import GameState, Fruit
from blockblast_ai_lab.vision.detector import analyze, decode_image, overlay
from blockblast_ai_lab.vision.tracker import Tracker
from blockblast_ai_lab.vision.training import train_manifest


def bgr(hsv):
    return tuple(int(v) for v in cv2.cvtColor(np.array([[hsv]],dtype=np.uint8),cv2.COLOR_HSV2BGR)[0,0])


def circle(image, x, y, r, level):
    cv2.circle(image,(x,y),r,bgr(PALETTE[level-1,:3]),-1)


def scene(fruits=True):
    """Проверка числовых якорей профиля, а не визуальная копия игры."""
    img=np.full((2048,921,3),bgr([22,100,250]),np.uint8)
    cv2.rectangle(img,(151,130),(770,230),bgr([0,105,143]),-1)
    for a,b in [((13,615),(908,620)),((13,1655),(908,1661)),((13,700),(20,1655)),((900,700),(907,1655))]:
        cv2.rectangle(img,a,b,bgr([20,28,253]),-1)
    for i, digit in enumerate("440"):
        cv2.putText(img,digit,(245+i*40,223),cv2.FONT_HERSHEY_SIMPLEX,1.3,bgr([22,35,250]),3)
    cv2.putText(img,"32240",(520,223),cv2.FONT_HERSHEY_SIMPLEX,1.3,bgr([90,120,240]),3)
    circle(img,460,615,68,4)
    for x,level in zip([602,682,749,817,884],[4,4,5,5,5]):
        circle(img,x,345,28,level)
    if fruits:
        circle(img,140,1510,68,4)
        circle(img,400,1510,79,5)
    return img


class VisionTests(unittest.TestCase):
    def test_synthetic_scene(self):
        image=scene()
        state=analyze(image)
        self.assertEqual(state.screen,"fruit_merge_candidate")
        self.assertEqual(sorted(f.level for f in state.fruits),[4,5])
        self.assertEqual(state.current.level,4)
        self.assertEqual([f.level for f in state.next_queue],[4,4,5,5,5])
        self.assertEqual((state.score,state.record),(440,32240))
        self.assertFalse(state.input_allowed)
        self.assertEqual(overlay(image,state).shape,image.shape)

    def test_touching_and_large_fruit(self):
        image=scene(False)
        expected=[(300,1418,11,227),(445,1125,4,68),(580,1125,4,68),(730,1485,7,122),(600,1300,3,52),(96,1570,1,30)]
        for x,y,level,radius in expected:
            circle(image,x,y,radius,level)
        state=analyze(image)
        self.assertEqual(len(state.fruits),len(expected))
        self.assertEqual(sorted(f.level for f in state.fruits),sorted(e[2] for e in expected))
        for x,y,level,radius in expected:
            f=min((f for f in state.fruits if f.level==level),key=lambda f:(f.x-x)**2+(f.y-y)**2)
            self.assertAlmostEqual(f.x,x,delta=6)
            self.assertAlmostEqual(f.y,y,delta=6)
            self.assertAlmostEqual(f.radius,radius,delta=8)
        self.assertFalse(state.input_allowed)

    def test_score_without_serif(self):
        from blockblast_ai_lab.vision.ocr import read_number
        image=np.full((46,308,3),bgr([0,105,143]),np.uint8)
        color=bgr([22,35,250])
        cv2.fillConvexPoly(image,np.array([(30,7),(37,7),(37,41),(31,41),(31,16),(24,20),(24,13)],np.int32),color)
        for i,digit in enumerate("0970"):
            cv2.putText(image,digit,(51+i*40,40),cv2.FONT_HERSHEY_SIMPLEX,1.3,color,3)
        score,confidence=read_number(image)
        self.assertEqual(score,10970)
        self.assertGreater(confidence,.67)

    def test_ocr_adjacent_digits_dont_merge(self):
        from blockblast_ai_lab.vision.ocr import read_number
        image=scene()[182:228,462:770]
        score,confidence=read_number(image,record=True)
        self.assertEqual(score,32240)
        self.assertGreaterEqual(confidence,.67)
        blank=np.zeros_like(image)
        self.assertEqual(read_number(blank,record=True),(None,0.))

    def test_motion_without_reliable_recognition(self):
        state=GameState("fruit_merge_candidate",921,2048,board={"x":30},fruits=(Fruit(4,100,1200,68,.99),),current=Fruit(4,460,615,68,.99),next_queue=(Fruit(5,602,345,30,.49),),warnings=("Неопределённость",))
        tracker=Tracker()
        tracker.update(state,1.)
        tracker.update(state,2.)
        result=tracker.update(state,3.)
        self.assertTrue(result.motion_stable)
        self.assertFalse(result.stable)
        self.assertFalse(result.input_allowed)

    def test_capture_and_overlay_same_frame(self):
        with tempfile.TemporaryDirectory() as temp, patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            root=Path(temp)
            image=root/"frame.png"
            overlay=root/"overlay.png"
            data=cv2.imencode(".png",scene())[1].tobytes()
            gateway.return_value.settings.data_dir=root
            gateway.return_value.capture.return_value=(Observation.create("phone",FrameGeometry(921,2048),len(data),"test"),data)
            args=["--data-dir",temp,"--json","vision","inspect","--save-frame",str(image),"--overlay",str(overlay)]
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(main(args),0)
            self.assertEqual(image.read_bytes(),data)
            self.assertTrue(overlay.exists())
            gateway.return_value.capture.assert_called_once()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(main(args),4)
            self.assertEqual(image.read_bytes(),data)

    def test_empty_and_rescaled(self):
        for size in [(921,2048),(1080,2400),(691,1536)]:
            s=analyze(cv2.resize(scene(False),size))
            self.assertEqual(s.screen,"fruit_merge_candidate")
            self.assertEqual(s.fruits,())
            self.assertEqual(s.current.level,4)
            self.assertAlmostEqual(s.current.x/size[0],.5,delta=.015)

    def test_unknown(self):
        for shape in [(900,1600,3),(2048,921,3)]:
            s=analyze(np.zeros(shape,np.uint8))
            self.assertEqual(s.screen,"unknown")
            self.assertIsNone(s.score)
            self.assertFalse(s.input_allowed)

    def test_decode_invalid(self):
        with self.assertRaises(ValueError):
            decode_image(b"invalid")

    def test_tracker(self):
        state=GameState("fruit_merge_candidate",921,2048,board={"x":30},fruits=(Fruit(4,100,1200,68,.99),),current=Fruit(4,460,615,68,.99),next_queue=(Fruit(5,602,345,30,.99),),score=0)
        t=Tracker()
        first=t.update(state,1.)
        self.assertIsNone(first.stable)
        second=t.update(state,2.)
        self.assertFalse(second.stable)
        third=t.update(state,3.)
        self.assertTrue(third.stable)
        self.assertEqual(first.fruits[0].track_id,third.fruits[0].track_id)
        moved=t.update(replace(state,fruits=(replace(state.fruits[0],x=130),)),4.)
        self.assertFalse(moved.stable)
        self.assertEqual(moved.fruits[0].vx,30.)
        self.assertFalse(t.update(GameState("unknown",921,2048),5.).stable)
        self.assertIsNone(t.update(state,6.).stable)
        with self.assertRaises(ValueError):
            t.update(state,6.)

    def test_model_roundtrip(self):
        model=bootstrap()
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"model.json"
            model.save(path)
            loaded=TinyMLP.load(path)
            np.testing.assert_allclose(loaded.predict(PALETTE[:,:3]),model.predict(PALETTE[:,:3]))
            with self.assertRaises(FileExistsError):
                model.save(path)
            path.write_text('{"schema_version":1,"architecture":"color_mlp_4_32_11"}')
            with self.assertRaises(ValueError):
                TinyMLP.load(path)

    def test_manifest_training(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            frames=[]
            for split, offset in [("train",0),("validation",1)]:
                image=np.zeros((120,700,3),np.uint8)
                labels=[]
                for level in range(1,12):
                    x=30+(level-1)*60
                    circle(image,x,60+offset,20,level)
                    labels.append({"level":level,"x":x,"y":60+offset,"radius":20})
                cv2.imwrite(str(root/(split+".png")),image)
                frames.append({"split":split,"image":split+".png","fruits":labels})
            path=root/"manifest.json"
            path.write_text(json.dumps({"schema_version":1,"frames":frames}))
            report=train_manifest(path,root/"model.json")
            self.assertEqual(report["validation_samples"],11)
            self.assertGreaterEqual(report["validation_accuracy"],.8)
            frames[1]["image"]="train.png"
            path.write_text(json.dumps({"schema_version":1,"frames":frames}))
            with self.assertRaises(ValueError):
                train_manifest(path,root/"another.json")

    def test_offline_cli_and_overlay(self):
        with tempfile.TemporaryDirectory() as temp, patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            root=Path(temp)
            image=root/"frame.png"
            cv2.imwrite(str(image),scene())
            output=root/"overlay.png"
            args=["--data-dir",temp,"--json","vision","analyze","--image",str(image),"--overlay",str(output)]
            stdout=io.StringIO()
            with contextlib.redirect_stdout(stdout):
                self.assertEqual(main(args),0)
            self.assertEqual(json.loads(stdout.getvalue())["game_state"]["score"],440)
            self.assertTrue(output.exists())
            gateway.return_value.capture.assert_not_called()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertNotEqual(main(args),0)

    def test_watch_pinned_device(self):
        with tempfile.TemporaryDirectory() as temp, patch("blockblast_ai_lab.cli.AdbGateway") as gateway, patch("blockblast_ai_lab.cli.time.sleep"):
            data=cv2.imencode(".png",scene())[1].tobytes()
            gateway.return_value.connect.return_value.serial="phone"
            gateway.return_value.capture.return_value=(Observation.create("phone",FrameGeometry(921,2048),len(data),"test"),data)
            out=io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(main(["--data-dir",temp,"--json","vision","watch","--frames","3"]),0)
            self.assertEqual([call.args for call in gateway.return_value.capture.call_args_list],[("phone",)]*3)
            report=json.loads(out.getvalue())
            self.assertFalse(report["input_sent"])
            self.assertTrue(report["frames"][-1]["game_state"]["stable"])
