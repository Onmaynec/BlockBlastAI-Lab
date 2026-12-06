"""Приёмка барьера ввода: реальные файлы и аварийный процесс, без телефона."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock,patch

from blockblast_ai_lab.agent.recovery import RecoveryGuard,evidence
from blockblast_ai_lab.agent.session import Session,read_status
from blockblast_ai_lab.agent.controller import run_session
from blockblast_ai_lab.agent.policy import choose_plan
from blockblast_ai_lab.agent.state import to_policy_observation
from blockblast_ai_lab.cli import main
from blockblast_ai_lab.core.errors import DeviceError,RecoveryRequired
from blockblast_ai_lab.core.locks import device_lock
from test_agent import state,next_state,live


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        home=patch("blockblast_ai_lab.core.locks.Path.home",return_value=self.root)
        home.start();self.addCleanup(home.stop)
        self.guard=RecoveryGuard("phone")
        self.sessions=self.root/"sessions"

    def session(self,serial="phone",execute=True):
        return Session(self.sessions,serial,"org.example.test",{"generation":1},execute,False)

    def test_marker_blocks_all_data_dirs_and_other_device_independent(self):
        session=self.session()
        with device_lock("phone"):
            self.guard.arm(session,"frame1")
            with self.assertRaisesRegex(RecoveryRequired,"agent recover"):
                self.guard.require_clear([self.root/"different-data"])
            RecoveryGuard("other").require_clear([])
            self.assertEqual(self.guard.pending()["session"],str(session.path.resolve()))
            self.assertEqual(self.guard.pending()["attempt"],1)
        # Замок ОС отпущен, но барьер сохранился.
        with device_lock("phone"),self.assertRaises(RecoveryRequired):
            RecoveryGuard("phone").require_clear([])

    def test_process_killed_after_intent(self):
        script="""
from pathlib import Path
from unittest.mock import patch
from blockblast_ai_lab.agent.recovery import RecoveryGuard
from blockblast_ai_lab.agent.session import Session
from blockblast_ai_lab.core.locks import device_lock
import os,sys
root=Path(sys.argv[1])
with patch("blockblast_ai_lab.core.locks.Path.home",return_value=root):
    with device_lock("phone"):
        session=Session(root/"sessions","phone","org.example.test",{"generation":1},True,False)
        RecoveryGuard("phone").arm(session,"frame1")
        session.event("intent",attempted=1,input_uncertain=True)
        os._exit(19)
"""
        result=subprocess.run([sys.executable,"-c",script,str(self.root)],capture_output=True,timeout=20)
        self.assertEqual(result.returncode,19,result.stderr)
        with device_lock("phone"):
            pending=self.guard.pending()
            path=Path(pending["session"])
            report=self.guard.report(path)
            self.assertTrue(report["requires_recovery"])
            self.assertIn("journal_uncertain",report["problems"])
            self.guard.acknowledge(path,report,{"ready":True,"score":440})
            self.guard.require_clear([self.sessions])
            self.assertEqual(read_status(path)["confirmed"],0)
            self.assertTrue(read_status(path)["input_uncertain"])
            self.assertEqual(self.guard.read()["state"],"resolved")

    def test_crash_before_intent_even_without_journal_evidence(self):
        session=self.session()
        self.guard.arm(session,"frame")
        report=self.guard.report(session.path)
        self.assertTrue(report["requires_recovery"])
        self.assertEqual(report["journal_counts"],[0,0,0])
        self.guard.acknowledge(session.path,report,{"ready":True})
        self.guard.require_clear([self.sessions])

    def test_legacy_partial_log_blocks_and_ack_does_not_rewrite(self):
        session=self.session()
        log=session.path/"events.jsonl"
        with log.open("ab") as file:file.write(b'{"kind":"intent"')
        before=log.read_bytes()
        with self.assertRaisesRegex(RecoveryRequired,"старой сессии"):
            self.guard.require_clear([self.sessions])
        report=self.guard.report(session.path)
        self.assertIn("journal_partial",report["problems"])
        self.guard.acknowledge(session.path,report,{"ready":True})
        self.assertEqual(log.read_bytes(),before)
        self.guard.require_clear([self.sessions])
        with log.open("ab") as file:file.write(b"more")
        with self.assertRaises(RecoveryRequired):self.guard.require_clear([self.sessions])

    def test_journal_status_disagreement_detected(self):
        session=self.session()
        with patch.object(session,"snapshot",side_effect=OSError("disk")):
            with self.assertRaises(OSError):session.event("intent",attempted=1,input_uncertain=True)
        report=evidence(session.path)
        self.assertIn("journal_status_mismatch",report["problems"])
        self.assertIn("journal_uncertain",report["problems"])
        self.assertEqual(read_status(session.path)["attempted"],0)
        with self.assertRaises(RecoveryRequired):self.guard.require_clear([self.sessions])

    def test_other_serial_and_clean_legacy_allowed(self):
        session=self.session("other");session.event("intent",attempted=1,input_uncertain=True)
        clean=self.session();clean.event("intent",attempted=1,input_uncertain=True)
        clean.event("submitted",submitted=1);clean.event("confirmed",confirmed=1,input_uncertain=False)
        clean.stop("done")
        self.guard.require_clear([self.sessions])

    def test_marker_corruption_and_wrong_recovery_fail_closed(self):
        session=self.session();other=self.session()
        self.guard.arm(session,"id")
        with self.assertRaises(RecoveryRequired):self.guard.report(other.path)
        with self.assertRaises(RecoveryRequired):self.guard.resolve(session.path,"confirmed",2)
        self.guard.path.write_text("bad",encoding="utf-8")
        with self.assertRaises(RecoveryRequired):self.guard.require_clear([])

    def test_status_corruption_with_marker_usable(self):
        session=self.session();self.guard.arm(session,"id")
        (session.path/"status.json").write_text("bad",encoding="utf-8")
        report=self.guard.report(session.path)
        self.assertEqual(report["serial"],"phone")
        self.assertEqual(report["package"],"org.example.test")
        self.assertIn("status_invalid",report["problems"])
        self.guard.acknowledge(session.path,report,{"ready":True})
        self.guard.require_clear([self.sessions])

    def test_cli_ack_requires_new_stable_same_package_observation(self):
        session=self.session();self.guard.arm(session,"id")
        session.event("intent",attempted=1,input_uncertain=True)
        args=["--data-dir",str(self.root),"--json","agent","recover","--session",str(session.path)]
        out=io.StringIO();err=io.StringIO()
        with patch("blockblast_ai_lab.cli.AdbGateway") as gw,patch("blockblast_ai_lab.agent.controller.inspect") as inspect,contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):
            self.assertEqual(main(args),0)
            self.assertTrue(json.loads(out.getvalue())["requires_recovery"])
            inspect.assert_not_called()
            for pkg,ready in (("org.example.other",True),("org.example.test",False)):
                inspect.return_value={"serial":"phone","package":pkg,"ready":ready,"reason":"не готов"}
                self.assertEqual(main(args+["--acknowledge"]),8)
                self.assertIsNotNone(self.guard.pending())
            inspect.return_value={"serial":"phone","package":"org.example.test","ready":True,"reason":None,
                                  "observation":{"observation_id":"fresh"},"game_state":{},"timings_ms":{}}
            self.assertEqual(main(args+["--acknowledge"]),0,err.getvalue())
            gw.return_value.drop.assert_not_called()
            self.assertIsNone(self.guard.pending())

    def test_controller_marker_before_send_and_clear_only_after_confirmation(self):
        s=state();a=next_state(s)
        for confirmed in (True,False):
            gw=Mock();policy=Mock();policy.identity={"generation":1};policy.warning=None
            policy.plan.side_effect=lambda st,t,c,g:choose_plan(st,to_policy_observation(st,t,c),[1.,2.,3.,1.,0.],[.1,.2,.4,.2,.1],1.,g,policy.identity)
            def send(*args,**kwargs):
                pending=self.guard.pending()
                self.assertIsNotNone(pending)
                self.assertIn("journal_uncertain",evidence(Path(pending["session"]))["problems"])
                if not confirmed:raise DeviceError("USB disconnected")
                return {"input":12.}
            gw.drop.side_effect=send
            with device_lock("phone"),patch("blockblast_ai_lab.agent.controller.Observer") as observer,contextlib.redirect_stderr(io.StringIO()):
                observer.return_value.capture.side_effect=[live(s),live(s),live(a)]
                result=run_session(gw,"phone","org.example.test",policy,None,self.sessions,True,1,1,.1,.6,"tap",5,False,
                                   recovery=self.guard,min_free_mib=0)
                self.assertEqual(result["exit_code"],0 if confirmed else 8)
                self.assertEqual(gw.drop.call_count,1)
                self.assertEqual(bool(self.guard.pending()),not confirmed)
                if confirmed:
                    events=[json.loads(line) for line in (Path(result["session"])/"events.jsonl").read_text(encoding="utf-8").splitlines()]
                    submitted=next(e for e in events if e["kind"]=="submitted")
                    self.assertEqual(submitted["details"]["timings_ms"]["input"],12.)
