"""Behavior Cloning + строго on-policy PPO для одной последовательной арены."""
from dataclasses import asdict, dataclass
import copy
import math
import statistics
import time
import torch
from torch import nn
from torch.nn import functional as F

from .model import ModelConfig,ObjectTransformer
from ..sim.environment import ArenaConfig,ParticleArena
from ..sim.policies import choose_action


@dataclass(frozen=True,slots=True)
class TrainConfig:
    seed: int=42
    turns: int=160
    rollout_steps: int=128
    batch_size: int=32
    epochs: int=4
    lr: float=.0003
    gamma: float=.99
    gae_lambda: float=.95
    clip: float=.2
    value_coef: float=.5
    entropy_coef: float=.01
    reward_scale: float=.1

    def __post_init__(self):
        for v,lo,hi in ((self.seed,0,2**31-1),(self.turns,2,1000),(self.rollout_steps,8,4096),(self.batch_size,2,512),(self.epochs,1,16)):
            if type(v) is not int or not lo<=v<=hi:raise ValueError("Параметр обучения вне допустимого диапазона.")
        for v,lo,hi in ((self.lr,1e-6,.01),(self.gamma,.8,1.),(self.gae_lambda,0.,1.),(self.clip,.02,.5),(self.value_coef,0.,2.),(self.entropy_coef,0.,.5),(self.reward_scale,.001,1.)):
            if type(v) not in (int,float) or not math.isfinite(v) or not lo<=v<=hi:raise ValueError("Некорректный коэффициент обучения.")


def select_device(requested):
    if requested not in ("auto","cpu","cuda"):raise ValueError("Неизвестное устройство.")
    if requested!="cpu" and torch.cuda.is_available():
        try:
            t=torch.tensor([2.,3.],device="cuda",requires_grad=True)
            (t*t).sum().backward()
            torch.cuda.synchronize()
            if not torch.equal(t.grad.cpu(),torch.tensor([4.,6.])):raise RuntimeError("Неверное вычисление.")
            return torch.device("cuda"),None
        except (RuntimeError,AssertionError) as exc:
            if requested=="cuda":raise ValueError("CUDA-проверка не прошла: "+str(exc)) from exc
            return torch.device("cpu"),"CUDA-проверка не прошла; выбран CPU."
    if requested=="cuda":raise ValueError("CUDA недоступна в установленном PyTorch. Установите CUDA-сборку.")
    return torch.device("cpu"),"CUDA недоступна; выбран CPU." if requested=="auto" else None


def compute_gae(rewards,values,next_values,boundaries,gamma,lam):
    """next_values уже обнуляются для терминала/невалидной физики."""
    if not (len(rewards)==len(values)==len(next_values)==len(boundaries)) or not rewards:
        raise ValueError("Некорректная траектория.")
    adv=[0.]*len(rewards);tail=0.
    for i in reversed(range(len(rewards))):
        delta=rewards[i]+gamma*next_values[i]-values[i]
        tail=delta+gamma*lam*(0. if boundaries[i] else tail)
        adv[i]=tail
    return adv,[a+v for a,v in zip(adv,values)]


class Trainer:
    def __init__(self,config: TrainConfig,model_config: ModelConfig,device):
        self.config=config;self.model_config=model_config;self.device=device
        torch.manual_seed(config.seed)
        self.model=ObjectTransformer(model_config).to(device)
        self.optimizer=torch.optim.AdamW(self.model.parameters(),lr=config.lr)
        self.generator=torch.Generator(device="cpu").manual_seed(config.seed+17)
        self.episode_index=0;self.env=ParticleArena(ArenaConfig(max_turns=config.turns),config.seed)
        self.steps=0;self.updates=0;self.bc_samples=0;self.bc_updates=0;self.completed_episodes=0
        self.last_metrics={}
        self.curriculum=False

    @property
    def parameters(self):
        return sum(p.numel() for p in self.model.parameters())

    def _value(self,obs):
        with torch.no_grad():
            _,value=self.model.predict([obs],self.device)
        return float(value.item())

    def _sample(self,obs):
        with torch.no_grad():
            logits,value=self.model.predict([obs],self.device)
            distribution=torch.distributions.Categorical(logits=logits[0])
            index=int(torch.multinomial(distribution.probs.cpu(),1,generator=self.generator).item())
            logp=float(distribution.log_prob(torch.tensor(index,device=self.device)).item())
        return index,logp,float(value.item())

    def _optimize(self,loss):
        if not bool(torch.isfinite(loss)):raise ValueError("Неконечная функция потерь; поколение не сохраняется.")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(),.5,error_if_nonfinite=True)
        self.optimizer.step()
        if any(not bool(torch.isfinite(p).all()) for p in self.model.parameters()):
            raise ValueError("Неконечные веса; поколение не сохраняется.")

    def behavior_clone(self,steps,epochs):
        if type(steps) is not int or not 1<=steps<=20000 or type(epochs) is not int or not 1<=epochs<=16:
            raise ValueError("BC: 1–20000 действий, 1–16 проходов.")
        # Отдельный диапазон seed; PPO-арена и её RNG не расходуются.
        start=time.perf_counter()
        env=ParticleArena(ArenaConfig(max_turns=self.config.turns),self.config.seed+2**32+self.bc_samples)
        episode=0;observations=[];targets=[];records=[];initial=env.snapshot()
        for _ in range(steps):
            obs=env.observe()
            u=choose_action(env,"heuristic",env.seed)
            action=round(u*(self.model_config.action_bins-1))
            result=env.step(self.model.action(action))
            observations.append(obs);targets.append(action)
            records.append({"seed":env.seed,"observation":obs,"action_index":action,"transition":result})
            if env.terminated or env.truncated:
                episode+=1
                env=ParticleArena(env.config,self.config.seed+2**32+self.bc_samples+episode)
        losses=[];accuracies=[]
        self.model.train()
        for _ in range(epochs):
            for chunk in torch.randperm(steps,generator=self.generator).split(self.config.batch_size):
                indices=chunk.tolist()
                labels=torch.tensor([targets[i] for i in indices],device=self.device)
                logits,_=self.model.predict([observations[i] for i in indices],self.device)
                loss=F.cross_entropy(logits,labels)
                accuracies.append(float((logits.argmax(-1)==labels).float().mean().item()))
                self._optimize(loss)
                losses.append(float(loss.item()))
        self.bc_samples+=steps;self.bc_updates+=1
        self.last_metrics={"phase":"bc","samples":steps,"epochs":epochs,"loss":statistics.mean(losses),"train_accuracy":statistics.mean(accuracies),"elapsed_s":time.perf_counter()-start}
        return self.last_metrics,{"schema_version":1,"phase":"bc","source":"heuristic","initial":initial,"records":records,"final":env.snapshot()}

    def next_arena_config(self):
        # Меняется только распределение новых объектов, не размеры и не физика.
        levels=(1,2,3,4) if self.episode_index<10 else (1,2,3,4,5) if self.episode_index<30 else (1,2,3,4,5,6)
        return ArenaConfig(max_turns=self.config.turns,spawn_levels=levels) if self.curriculum else ArenaConfig(max_turns=self.config.turns)

    def rollout(self):
        self.model.eval()
        initial=self.env.snapshot()
        records=[];scores=[]
        for _ in range(self.config.rollout_steps):
            obs=self.env.observe()
            action,logp,value=self._sample(obs)
            seed=self.env.seed
            arena_config=asdict(self.env.config)
            result=self.env.step(self.model.action(action))
            done=result["terminated"] or result["truncated"]
            # Bootstrap только для реального ограничителя времени, не для unsettled.
            if done:
                next_value=self._value(result["observation"]) if result["reason"]=="turn_limit" else 0.
                scores.append(result["observation"]["score"])
                self.completed_episodes+=1;self.episode_index+=1
                self.env=ParticleArena(self.next_arena_config(),self.config.seed+self.episode_index)
            else:
                next_value=None
            records.append({"seed":seed,"arena_config":arena_config,"observation":obs,"action_index":action,"old_logprob":logp,"value":value,
                            "next_value":next_value,"boundary":done,"transition":result})
        for i,record in enumerate(records):
            if record["next_value"] is None:
                record["next_value"]=records[i+1]["value"] if i+1<len(records) else self._value(self.env.observe())
        self.steps+=len(records)
        return records,scores,initial

    def ppo(self):
        start=time.perf_counter();records,scores,initial=self.rollout();c=self.config
        rewards=[r["transition"]["reward"] for r in records];values=[r["value"] for r in records]
        adv,returns=compute_gae([r*c.reward_scale for r in rewards],values,[r["next_value"] for r in records],[r["boundary"] for r in records],c.gamma,c.gae_lambda)
        advantages=torch.tensor(adv,dtype=torch.float32,device=self.device)
        advantages=(advantages-advantages.mean())/(advantages.std(unbiased=False)+1e-8)
        returns=torch.tensor(returns,dtype=torch.float32,device=self.device)
        old_logp=torch.tensor([r["old_logprob"] for r in records],device=self.device)
        actions=torch.tensor([r["action_index"] for r in records],device=self.device)
        metrics=[]
        self.model.train()
        for _ in range(c.epochs):
            for chunk in torch.randperm(len(records),generator=self.generator).split(c.batch_size):
                ids=chunk.tolist();indices=chunk.to(self.device)
                logits,new_values=self.model.predict([records[i]["observation"] for i in ids],self.device)
                distribution=torch.distributions.Categorical(logits=logits)
                logp=distribution.log_prob(actions[indices])
                logratio=logp-old_logp[indices];ratio=logratio.exp()
                a=advantages[indices]
                policy_loss=-torch.minimum(ratio*a,ratio.clamp(1-c.clip,1+c.clip)*a).mean()
                value_loss=F.mse_loss(new_values,returns[indices])
                entropy=distribution.entropy().mean()
                loss=policy_loss+c.value_coef*value_loss-c.entropy_coef*entropy
                self._optimize(loss)
                metrics.append({"policy_loss":float(policy_loss.item()),"value_loss":float(value_loss.item()),"entropy":float(entropy.item()),
                                "approx_kl":float(((ratio-1)-logratio).mean().item()),"clip_fraction":float(((ratio-1).abs()>c.clip).float().mean().item())})
        self.updates+=1
        self.last_metrics={"phase":"ppo","update":self.updates,"steps":len(records),"reward_mean":statistics.mean(rewards),"reward_scale":c.reward_scale,
                           "completed_episodes":len(scores),"mean_completed_score":statistics.mean(scores) if scores else None,
                           "current_score":self.env.score,"elapsed_s":time.perf_counter()-start,
                           **{key:statistics.mean(row[key] for row in metrics) for key in metrics[0]}}
        return self.last_metrics,{"schema_version":1,"phase":"ppo","source":"on_policy","initial":initial,"records":records,"final":self.env.snapshot()}

    def state(self):
        return {"schema_version":1,"architecture":"object_transformer_v1","config":asdict(self.config),"model_config":asdict(self.model_config),
                "model":self.model.state_dict(),"optimizer":self.optimizer.state_dict(),"generator":self.generator.get_state(),
                "torch_rng":torch.get_rng_state(),"cuda_rng":torch.cuda.get_rng_state_all() if self.device.type=="cuda" else [],
                "environment":self.env.snapshot(),"episode_index":self.episode_index,"steps":self.steps,"updates":self.updates,
                "bc_samples":self.bc_samples,"bc_updates":self.bc_updates,"completed_episodes":self.completed_episodes,"last_metrics":self.last_metrics,
                "device":str(self.device),"curriculum":self.curriculum}

    @classmethod
    def restore(cls,state,device):
        if not isinstance(state,dict) or state.get("schema_version")!=1 or state.get("architecture")!="object_transformer_v1":
            raise ValueError("Несовместимый checkpoint.")
        try:
            trainer=cls(TrainConfig(**state["config"]),ModelConfig(**state["model_config"]),device)
            trainer.model.load_state_dict(state["model"],strict=True)
            if any(not bool(torch.isfinite(p).all()) for p in trainer.model.parameters()):raise ValueError("Неконечные веса.")
            trainer.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
            for values in trainer.optimizer.state.values():
                for tensor in values.values():
                    if isinstance(tensor,torch.Tensor) and not bool(torch.isfinite(tensor).all()):
                        raise ValueError("Неконечное состояние оптимизатора.")
            trainer.generator.set_state(state["generator"].cpu())
            torch.set_rng_state(state["torch_rng"].cpu())
            if device.type=="cuda" and state.get("cuda_rng") and len(state["cuda_rng"])==torch.cuda.device_count():
                torch.cuda.set_rng_state_all([r.cpu() for r in state["cuda_rng"]])
            trainer.env=ParticleArena.from_snapshot(state["environment"])
            for key in ("episode_index","steps","updates","bc_samples","bc_updates","completed_episodes"):
                value=state[key]
                if type(value) is not int or value<0:raise ValueError("Некорректный счётчик.")
                setattr(trainer,key,value)
            if trainer.env.seed!=trainer.config.seed+trainer.episode_index or trainer.env.config.max_turns!=trainer.config.turns or trainer.env.terminated or trainer.env.truncated or trainer.completed_episodes!=trainer.episode_index:
                raise ValueError("Несогласованное состояние арены.")
            trainer.curriculum=state.get("curriculum",False)
            if type(trainer.curriculum) is not bool:raise ValueError("Некорректный curriculum.")
            trainer.last_metrics=state["last_metrics"]
            return trainer
        except (KeyError,TypeError,RuntimeError,IndexError) as exc:
            raise ValueError("Не удалось восстановить checkpoint: "+str(exc)) from exc
