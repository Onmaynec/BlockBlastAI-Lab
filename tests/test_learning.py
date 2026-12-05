"""Реальное обучение и возобновление; базовые команды не требуют PyTorch."""
import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest
from unittest.mock import patch

HAS_TORCH=importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch
    from blockblast_ai_lab.learning.model import ModelConfig,ObjectTransformer
    from blockblast_ai_lab.learning.trainer import Trainer,TrainConfig,compute_gae,select_device
    from blockblast_ai_lab.learning.checkpoints import run_lock,save_generation,load_checkpoint,load_manifest
    from blockblast_ai_lab.learning.evaluation import evaluate
from blockblast_ai_lab.cli import main
from blockblast_ai_lab.sim.environment import ParticleArena
from blockblast_ai_lab.sim.experiments import canonical


@unittest.skipUnless(HAS_TORCH,"PyTorch не установлен; тесты ML выполняются в отдельном CI.")
class LearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def trainer(self):
        return Trainer(TrainConfig(seed=42,turns=12,rollout_steps=16,batch_size=8,epochs=2),ModelConfig(),torch.device("cpu"))

    def test_mask_and_permutation(self):
        trainer=self.trainer()
        a=ParticleArena(seed=55)
        a.step(.25);a.step(.75);a.step(.5)
        obs=a.observe()
        shuffled=copy.deepcopy(obs);shuffled["particles"].reverse()
        trainer.model.eval()
        with torch.no_grad():
            p,v=trainer.model.predict([obs],trainer.device)
            pp,vv=trainer.model.predict([shuffled,ParticleArena(seed=5).observe()],trainer.device)
        self.assertEqual(p.shape,(1,41));self.assertEqual(v.shape,(1,))
        torch.testing.assert_close(p[0],pp[0],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(v[0],vv[0],rtol=1e-5,atol=1e-6)
        with torch.no_grad():
            p0,v0=trainer.model.predict([ParticleArena(seed=5).observe()],trainer.device)
        torch.testing.assert_close(p0[0],pp[1],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(v0[0],vv[1],rtol=1e-5,atol=1e-6)

    def test_gae_boundaries(self):
        adv,returns=compute_gae([1.,2.,3.],[.5,.5,.5],[.5,4.,0.],[False,True,True],.9,1.)
        self.assertAlmostEqual(adv[2],2.5)
        self.assertAlmostEqual(adv[1],5.1)
        self.assertAlmostEqual(adv[0],.95+.9*5.1)
        self.assertAlmostEqual(returns[1],5.6)

    def test_actual_weight_update_and_rollout(self):
        t=self.trainer()
        before={k:v.clone() for k,v in t.model.state_dict().items()}
        metrics,experience=t.behavior_clone(24,2)
        self.assertEqual(t.bc_samples,24)
        self.assertEqual(len(experience["records"]),24)
        self.assertEqual(t.steps,0)
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in t.model.state_dict().items()))
        before={k:v.clone() for k,v in t.model.state_dict().items()}
        metrics,experience=t.ppo()
        self.assertEqual((t.updates,t.steps),(1,16))
        self.assertGreaterEqual(t.completed_episodes,1)
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in t.model.state_dict().items()))
        for r in experience["records"]:
            self.assertTrue(r["old_logprob"]<=0)
            if r["transition"]["reason"] in ("overflow","spawn_blocked","unsettled"):
                self.assertEqual(r["next_value"],0.)
            self.assertEqual(r["transition"]["action"],t.model.action(r["action_index"]))
        self.assertTrue(all(torch.isfinite(v).all() for v in t.model.state_dict().values()))

    def test_checkpoint_exact_resume(self):
        t=self.trainer()
        t.behavior_clone(16,1);t.ppo()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with run_lock(root): m=save_generation(root,t,None)
            manifest,state=load_checkpoint(root)
            restored=Trainer.restore(state,torch.device("cpu"))
            self.assertEqual(manifest["generation"],1)
            self.assertEqual(canonical(t.env.snapshot()),canonical(restored.env.snapshot()))
            self.assertEqual(t.steps,restored.steps)
            self.assertEqual(t.optimizer.state_dict().keys(),restored.optimizer.state_dict().keys())
            _,a=t.ppo();_,b=restored.ppo()
            self.assertEqual(canonical(a),canonical(b))
            for k,v in t.model.state_dict().items():
                torch.testing.assert_close(v,restored.model.state_dict()[k],rtol=0,atol=0)
            with run_lock(root): m2=save_generation(root,t,a,1)
            self.assertEqual(m2["generation"],2)
            self.assertTrue((root/"generation-00000001.pt").exists())
            self.assertEqual(load_manifest(root)["generation"],2)
            self.assertEqual(load_manifest(root,1)["generation"],1)
            path=root/m2["experience"]["file"]
            path.write_bytes(path.read_bytes()+b"x")
            with self.assertRaisesRegex(ValueError,"целостность опыта"):load_manifest(root)
            self.assertEqual(load_manifest(root,1)["generation"],1)

    def test_corrupted_checkpoint(self):
        t=self.trainer()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with run_lock(root):m=save_generation(root,t,None)
            p=root/m["checkpoint"];p.write_bytes(p.read_bytes()+b"invalid")
            with self.assertRaisesRegex(ValueError,"целостность checkpoint"):load_checkpoint(root)

    def test_atomic_latest_after_failed_write(self):
        t=self.trainer()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with run_lock(root):save_generation(root,t,None)
            actual=__import__("blockblast_ai_lab.learning.checkpoints",fromlist=["_json"])._json
            def interrupted(path,value,replace=False):
                if path.name=="latest.json":raise OSError("Имитированный сбой.")
                return actual(path,value,replace)
            with run_lock(root),patch("blockblast_ai_lab.learning.checkpoints._json",side_effect=interrupted):
                with self.assertRaises(OSError):save_generation(root,t,None,1)
            self.assertEqual(load_manifest(root)["generation"],1)
            with run_lock(root):m=save_generation(root,t,None,1)
            self.assertEqual(m["generation"],3)
            self.assertTrue((root/"generation-00000001.pt").exists())

    def test_exclusive_process_lock(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            code="from pathlib import Path; import sys; from blockblast_ai_lab.learning.checkpoints import run_lock; lock=run_lock(Path(sys.argv[1])); lock.__enter__()"
            with run_lock(root):
                result=subprocess.run([sys.executable,"-c",code,temp],capture_output=True,timeout=60)
                self.assertNotEqual(result.returncode,0)
            with run_lock(root):pass

    def test_eval_isolated(self):
        t=self.trainer();state=canonical(t.env.snapshot())
        with self.assertRaises(ValueError):evaluate(t,t.config.seed,1,6)
        result=evaluate(t,1000000000,2,6)
        self.assertEqual(result["episodes"],2)
        self.assertEqual(canonical(t.env.snapshot()),state)
        self.assertEqual(t.steps,0)
        self.assertEqual(sum(result["neural_vs"]["heuristic"][x] for x in ("wins","ties","losses")),2)

    def test_device_cpu_and_cuda_failure(self):
        self.assertEqual(select_device("cpu")[0].type,"cpu")
        with patch("torch.cuda.is_available",return_value=False):
            self.assertEqual(select_device("auto")[0].type,"cpu")
            with self.assertRaises(ValueError):select_device("cuda")

    def test_cli_training_resume_and_recovery(self):
        with tempfile.TemporaryDirectory() as temp,patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            root=Path(temp)
            def invoke(args):
                out=io.StringIO()
                with contextlib.redirect_stdout(out),contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(main(["--data-dir",temp,"--json","learn",*args,"--run-dir",str(root/"run")]),0)
                return json.loads(out.getvalue())
            m=invoke(["train","--device","cpu","--threads","1","--updates","1","--bc-steps","8","--bc-epochs","1","--rollout-steps","8","--batch-size","4","--epochs","1","--turns","12"])["manifest"]
            self.assertEqual((m["generation"],m["steps"],m["bc_samples"]),(3,8,8))
            m=invoke(["train","--device","cpu","--threads","1","--resume","--updates","1"])["manifest"]
            self.assertEqual((m["generation"],m["steps"],m["bc_samples"]),(4,16,8))
            self.assertEqual(invoke(["status"])["manifest"]["generation"],4)
            m=invoke(["train","--device","cpu","--threads","1","--resume","--resume-generation","3","--updates","1"])["manifest"]
            self.assertEqual((m["generation"],m["steps"],m["previous_generation"]),(5,16,3))
            self.assertEqual(invoke(["evaluate","--device","cpu","--threads","1","--episodes","1","--turns","6"])["generation"],5)
            self.assertTrue((root/"run"/"generation-00000004.pt").exists())
            gateway.return_value.capture.assert_not_called()
            gateway.return_value.connect.assert_not_called()


@unittest.skipUnless(HAS_TORCH,"PyTorch не установлен.")
class LearningLabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_lossless_archive_and_legacy_resume(self):
        from blockblast_ai_lab.learning.storage import compact
        t=Trainer(TrainConfig(turns=12,rollout_steps=8,batch_size=4,epochs=1),ModelConfig(),torch.device("cpu"))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            # Эмулируем checkpoint v0.4.0 без нового поля curriculum.
            old=t.state();old.pop("curriculum")
            with run_lock(root),patch.object(t,"state",return_value=old):
                m1=save_generation(root,t,None)
            m1_bytes=(root/m1["checkpoint"]).read_bytes()
            t.ppo()
            with run_lock(root):
                m2=save_generation(root,t,None,1)
                result=compact(root,1)
            self.assertEqual(result["archived"],1)
            self.assertGreater(result["saved_bytes"],0)
            self.assertFalse((root/m1["checkpoint"]).exists())
            import gzip
            archive=root/(m1["checkpoint"]+".gz")
            self.assertEqual(gzip.decompress(archive.read_bytes()),m1_bytes)
            self.assertEqual(load_manifest(root,1),m1)
            restored=Trainer.restore(load_checkpoint(root,1)[1],torch.device("cpu"))
            self.assertFalse(restored.curriculum)
            self.assertEqual(restored.steps,0)
            self.assertEqual(load_manifest(root),m2)
            with run_lock(root):self.assertEqual(compact(root,1)["archived"],0)
            archive.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"целостность checkpoint"):load_checkpoint(root,1)
            self.assertEqual(load_manifest(root),m2)

    def test_archive_bad_copy_preserves_original(self):
        from blockblast_ai_lab.learning.storage import compact
        t=Trainer(TrainConfig(turns=12,rollout_steps=8,batch_size=4,epochs=1),ModelConfig(),torch.device("cpu"))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with run_lock(root):
                m=save_generation(root,t,None)
                save_generation(root,t,None,1)
                (root/(m["checkpoint"]+".gz")).write_bytes(b"bad")
                with self.assertRaisesRegex(ValueError,"[Аа]рхив"):compact(root,1)
            self.assertEqual(load_manifest(root,1),m)
            self.assertTrue((root/m["checkpoint"]).exists())

    def test_curriculum_switch_only_at_boundary(self):
        t=Trainer(TrainConfig(turns=3,rollout_steps=8,batch_size=4,epochs=1),ModelConfig(),torch.device("cpu"))
        t.curriculum=True
        records,_,_=t.rollout()
        self.assertEqual(tuple(records[0]["arena_config"]["spawn_levels"]),(1,2,3,4,5,6))
        self.assertEqual(tuple(records[3]["arena_config"]["spawn_levels"]),(1,2,3,4))
        restored=Trainer.restore(t.state(),torch.device("cpu"))
        self.assertTrue(restored.curriculum)
        self.assertEqual(canonical(t.env.snapshot()),canonical(restored.env.snapshot()))
        restored.episode_index=10
        self.assertEqual(restored.next_arena_config().spawn_levels,(1,2,3,4,5))
        restored.episode_index=30
        self.assertEqual(restored.next_arena_config().spawn_levels,(1,2,3,4,5,6))

    def test_loop_history_limits_and_fixed_validation(self):
        with tempfile.TemporaryDirectory() as temp,patch("blockblast_ai_lab.cli.AdbGateway") as gateway:
            root=Path(temp)
            def invoke(args,expect=0):
                out=io.StringIO()
                with contextlib.redirect_stdout(out),contextlib.redirect_stderr(io.StringIO()):
                    code=main(["--data-dir",temp,"--json","learn",*args,"--run-dir",str(root/"run")])
                self.assertEqual(code,expect)
                return json.loads(out.getvalue()) if code==0 else None
            initial=invoke(["train","--device","cpu","--threads","1","--updates","0","--bc-steps","0","--turns","12","--rollout-steps","8","--batch-size","4","--epochs","1"])
            self.assertEqual(initial["manifest"]["generation"],1)
            common=["loop","--device","cpu","--threads","1","--updates","2","--eval-every","1","--keep-raw","1","--min-free-mib","0"]
            result=invoke(common+["--eval-episodes","1","--eval-turns","6","--curriculum"])
            self.assertEqual(result["updates_completed"],2)
            self.assertEqual(result["latest_generation"],3)
            self.assertIsNotNone(result["best"])
            self.assertEqual(len([r for r in result["rows"] if r["validation_score"] is not None]),3)
            self.assertEqual(result["archived"],2)
            self.assertEqual(invoke(["history","--limit","1"])["rows"][0]["generation"],3)
            invoke(common+["--eval-episodes","2"],2)
            stopped=invoke(common+["--max-storage-mib","1"])
            self.assertEqual(stopped["stop_reason"],"storage_limit")
            self.assertEqual(stopped["updates_completed"],0)
            self.assertEqual(stopped["latest_generation"],3)
            resumed=invoke(common+["--no-curriculum"])
            self.assertEqual(resumed["latest_generation"],5)
            self.assertEqual(load_checkpoint(root/"run")[1]["curriculum"],False)
            self.assertEqual(resumed["protocol"],result["protocol"])
            gateway.return_value.capture.assert_not_called()
            gateway.return_value.connect.assert_not_called()

    def test_invalid_eval_does_not_pin_protocol(self):
        from blockblast_ai_lab.learning.lab import protocol
        from types import SimpleNamespace
        t=Trainer(TrainConfig(),ModelConfig(),torch.device("cpu"))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            args=SimpleNamespace(eval_seed=t.config.seed,eval_episodes=1,eval_turns=3)
            with self.assertRaisesRegex(ValueError,"пересекается"):protocol(root,args,t)
            self.assertFalse((root/"validation.json").exists())

    def test_interrupt_and_archive_trained_checkpoint(self):
        from blockblast_ai_lab.learning.storage import compact
        from blockblast_ai_lab.learning.lab import run
        from types import SimpleNamespace
        t=Trainer(TrainConfig(turns=12,rollout_steps=8,batch_size=4,epochs=1),ModelConfig(),torch.device("cpu"))
        t.ppo()
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            with run_lock(root):
                m=save_generation(root,t,None)
                t.ppo()
                save_generation(root,t,None,m["generation"])
                compact(root,1)
            _,state=load_checkpoint(root,1)
            a=Trainer.restore(state,torch.device("cpu"))
            b=Trainer.restore(state,torch.device("cpu"))
            _,a_exp=a.ppo();_,b_exp=b.ppo()
            self.assertEqual(canonical(a_exp),canonical(b_exp))
            for key,v in a.model.state_dict().items():
                torch.testing.assert_close(v,b.model.state_dict()[key],rtol=0,atol=0)
            args=SimpleNamespace(run_dir=root,updates=0,eval_every=1,keep_raw=1,max_minutes=0,min_free_mib=0,max_storage_mib=0,
                                 curriculum=None,no_archive=False,eval_seed=None,eval_episodes=1,eval_turns=3)
            with patch.object(Trainer,"ppo",side_effect=KeyboardInterrupt),contextlib.redirect_stderr(io.StringIO()):
                result=run(args,torch.device("cpu"))
            self.assertEqual(result["stop_reason"],"interrupted")
            self.assertEqual(result["latest_generation"],2)
            self.assertEqual(result["updates_completed"],0)
