"""Детерминированная самостоятельная арена, без телефона и игровых ассетов."""
import contextlib
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from blockblast_ai_lab.cli import main
from blockblast_ai_lab.sim.environment import ArenaConfig, ParticleArena, Particle
from blockblast_ai_lab.sim.experiments import canonical, compare, digest, run_episode, verify_replay
from blockblast_ai_lab.sim.policies import choose_action


class ArenaTests(unittest.TestCase):
    def test_seed_and_queue(self):
        a,b=ParticleArena(seed=52),ParticleArena(seed=52)
        self.assertEqual(a.snapshot(),b.snapshot())
        self.assertNotEqual(a.snapshot()["rng"],ParticleArena(seed=53).snapshot()["rng"])
        expected=a.queue[0]
        a.step(.25)
        self.assertEqual(a.current,expected)
        self.assertEqual(len(a.queue),a.config.queue_size)

    def test_merge_chain_and_score(self):
        env=ParticleArena(ArenaConfig(spawn_levels=(1,),max_turns=4))
        for _ in range(4): result=env.step(.5)
        self.assertEqual(env.score,8)
        self.assertEqual(len(env.bodies),1)
        self.assertEqual(env.bodies[0].rank,3)
        self.assertTrue(result["settled"])
        self.assertEqual(result["reason"],"turn_limit")
        self.assertTrue(result["truncated"])
        self.assertFalse(result["terminated"])
        self.assertEqual(sum(m["points"] for m in result["merges"]),result["score_delta"])
        self.assertAlmostEqual(sum(result["reward_parts"].values()),result["reward"])
        with self.assertRaises(ValueError):env.step(.5)

    def test_bounds_and_rest(self):
        a=ParticleArena(seed=42)
        for u in (0.,1.,.1,.9,.5,.5,.5,0.,1.):
            outcome=a.step(u)
            self.assertTrue(outcome["settled"])
            for p in a.bodies:
                r=a.radius(p.rank)
                self.assertGreaterEqual(p.x,r-1e-10)
                self.assertLessEqual(p.x,a.config.width-r+1e-10)
                self.assertLessEqual(p.y,a.config.height-r+1e-10)
                self.assertGreaterEqual(p.y,r-1e-10)
                self.assertEqual((p.vx,p.vy),(0.,0.))
            self.assertLess(a.max_penetration(),.03)

    def test_invalid_action_no_mutation(self):
        a=ParticleArena(seed=1)
        initial=canonical(a.snapshot())
        for u in (-.01,1.01,float("nan"),float("inf"),True,"0.5"):
            with self.subTest(u=u),self.assertRaises(ValueError):
                a.step(u)
            self.assertEqual(canonical(a.snapshot()),initial)

    def test_end_reasons(self):
        c=ArenaConfig(spawn_levels=(6,),max_ticks=30)
        a=ParticleArena(c)
        r=a.step(.5)
        self.assertTrue(r["truncated"])
        self.assertEqual(r["reason"],"unsettled")
        b=ParticleArena(ArenaConfig(spawn_levels=(6,)))
        b.bodies=[Particle(1,6,.5,b.radius(6))]
        b.next_id=2
        r=b.step(.5)
        self.assertTrue(r["terminated"])
        self.assertEqual(r["reason"],"spawn_blocked")
        self.assertEqual(len(b.bodies),1)

    def test_snapshot_resume_exact(self):
        initial=ParticleArena(seed=9)
        run_episode(initial,"random",steps=7)
        state=json.loads(canonical(initial.snapshot()))
        resumed=ParticleArena.from_snapshot(state)
        for i in range(10):
            action=choose_action(initial,"random",initial.seed)
            self.assertEqual(action,choose_action(resumed,"random",resumed.seed))
            self.assertEqual(canonical(initial.step(action)),canonical(resumed.step(action)))
        self.assertEqual(canonical(initial.snapshot()),canonical(resumed.snapshot()))
        # Некорректное восстановление не меняет живой экземпляр.
        before=canonical(resumed.snapshot())
        bad=copy.deepcopy(state);bad["next_id"]=0
        with self.assertRaises(ValueError):resumed.restore(bad)
        self.assertEqual(canonical(resumed.snapshot()),before)

    def test_snapshot_corruption(self):
        e=ParticleArena(seed=42);e.step(.5)
        source=json.loads(canonical(e.snapshot()))
        for key,value in (("current",123),("turn",-1),("rng",[3,[1],None]),("total_reward",float("inf")),("terminated","yes")):
            item=copy.deepcopy(source);item[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):ParticleArena.from_snapshot(item)
        item=copy.deepcopy(source);item["bodies"][0]["x"]=-1
        with self.assertRaises(ValueError):ParticleArena.from_snapshot(item)

    def test_heuristic_prefers_same_rank(self):
        e=ParticleArena(ArenaConfig(spawn_levels=(2,)))
        e.step(.2)
        self.assertAlmostEqual(choose_action(e,"heuristic",e.seed),.2,delta=.03)
        before=e.score
        e.step(choose_action(e,"heuristic",e.seed))
        self.assertGreater(e.score,before)

    def test_replay_and_tamper(self):
        a=ParticleArena(seed=42)
        report,replay=run_episode(a,"heuristic",steps=12,record=True)
        replay=json.loads(canonical(replay))
        self.assertTrue(verify_replay(replay)["verified"])
        self.assertEqual(verify_replay(replay)["score"],report["score"])
        bad=copy.deepcopy(replay);bad["steps"][0]["reward"]+=1
        with self.assertRaisesRegex(ValueError,"контрольная сумма"):verify_replay(bad)
        bad.pop("sha256");bad["sha256"]=digest(bad)
        with self.assertRaisesRegex(ValueError,"шаге 1"):verify_replay(bad)

    def test_compare_paired(self):
        report=compare(42,2,12)
        self.assertEqual([row["seed"] for row in report["runs"]],[42,43])
        self.assertEqual(sum(report["paired_difference"][k] for k in ("wins","ties","losses")),2)
        self.assertFalse(report["input_sent"])
        for policy in ("random","heuristic"):
            self.assertEqual(report["summary"][policy]["mean_turns"],12)
        for args in ((42,0,10),(42,2,301),(-1,2,10)):
            with self.assertRaises(ValueError):compare(*args)

    def test_cli_no_adb_and_resume(self):
        with tempfile.TemporaryDirectory() as temp,patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            root=Path(temp);snapshot=root/"state.json";replay=root/"replay.json";render=root/"render.png"
            def invoke(args):
                out=io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(main(["--data-dir",temp,"--json","sim",*args]),0)
                return json.loads(out.getvalue())
            r=invoke(["run","--steps","5","--save-snapshot",str(snapshot),"--replay",str(replay),"--render",str(render)])
            self.assertEqual(r["turn"],5)
            self.assertTrue(render.read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(invoke(["inspect","--snapshot",str(snapshot)])["observation"]["turn"],5)
            self.assertTrue(invoke(["replay","--file",str(replay)])["verified"])
            self.assertEqual(invoke(["run","--resume",str(snapshot),"--steps","4"])["turn"],9)
            gateway.return_value.capture.assert_not_called()
            gateway.return_value.connect.assert_not_called()
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertNotEqual(main(["--data-dir",temp,"sim","run","--steps","2","--save-snapshot",str(snapshot)]),0)
            self.assertEqual(json.loads(snapshot.read_text())["turn"],5)
