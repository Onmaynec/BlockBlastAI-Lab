"""Офлайн-имитация проверенных действий, не PPO и не доказательство эксперта."""
from pathlib import Path
import math
import statistics

from .registry import approved, require
from ..core.locks import run_lock


def load_model(run_dir, generation, device):
    import torch
    from ..learning.checkpoints import load_checkpoint
    from ..learning.trainer import Trainer
    manifest, state = load_checkpoint(run_dir, generation)
    return manifest, Trainer.restore(state, device)


def evaluate_rows(trainer, rows):
    import torch
    from torch.nn import functional as F
    require(bool(rows), "Нет проверенных действий в выборке.")
    require(all(r["action_bins"] == trainer.model_config.action_bins for r in rows),
            "Размер пространства действий не совпадает с моделью.")
    trainer.model.eval()
    total_loss=0.;correct=0;distance=0.;by_session={}
    with torch.inference_mode():
        for start in range(0,len(rows),32):
            part=rows[start:start+32]
            labels=torch.tensor([r["action_index"] for r in part],device=trainer.device)
            logits,_=trainer.model.predict([r["policy_observation"] for r in part],trainer.device)
            losses=F.cross_entropy(logits,labels,reduction="none")
            require(bool(torch.isfinite(losses).all()),"Неконечный результат оценки.")
            pred=logits.argmax(-1)
            total_loss+=float(losses.sum().item());correct+=int((pred==labels).sum().item())
            distance+=float((pred-labels).abs().sum().item())/(trainer.model_config.action_bins-1)
            for row,ok in zip(part,(pred==labels).cpu().tolist()):
                c=by_session.setdefault(row["session_id"],[0,0]);c[0]+=int(ok);c[1]+=1
    return {"samples":len(rows),"sessions":len(by_session),"devices":len({r["device_group"] for r in rows}),
            "loss":total_loss/len(rows),"action_accuracy":correct/len(rows),"mean_action_distance":distance/len(rows),
            "macro_session_accuracy":statistics.mean(a/b for a,b in by_session.values()),
            "split_unit":rows[0]["split_unit"],"partitions":len({r["split_group"] for r in rows}),
            "metric_scope":"imitation_of_recorded_actions_not_game_strength"}


def adapt(root,run_dir,generation,output,source,device,epochs=2,lr=.0001):
    import torch
    from torch.nn import functional as F
    from ..learning.checkpoints import save_generation
    require(type(epochs) is int and 1<=epochs<=16 and type(lr) in (float,int) and math.isfinite(lr) and 1e-6<=lr<=.001,
            "Некорректные параметры адаптации.")
    require(output.resolve()!=run_dir.resolve() and not output.exists(), "Нужен новый каталог, исходное обучение не меняется.")
    # Один согласованный снимок реестра, не используем test при подгонке.
    with run_lock(root,busy_message="Реестр опыта занят."):
        train,_,train_hashes=approved(root,source,"train")
        val,_,val_hashes=approved(root,source,"validation")
    require(0<len(train)<=20000 and 0<len(val)<=20000,"Нужны непустые train/validation (до 20000 действий).")
    with run_lock(run_dir):
        manifest,trainer=load_model(run_dir,generation,device)
        from ..learning.final_test import reserved_protocols,exploratory_protocols
        from .registry import parsed,bounded
        inherited=reserved_protocols(run_dir)
        explored=exploratory_protocols(run_dir)
        validation=parsed(bounded(run_dir/"validation.json",4096)) if (run_dir/"validation.json").exists() else None
    before=evaluate_rows(trainer,val)
    require(all(r["action_bins"]==trainer.model_config.action_bins for r in train),"Несовместимые действия.")
    # Новое состояние оптимизатора; счётчики лабораторного PPO/BC не меняются.
    trainer.optimizer=torch.optim.AdamW(trainer.model.parameters(),lr=lr)
    trainer.model.train()
    losses=[]
    for _ in range(epochs):
        for chunk in torch.randperm(len(train),generator=trainer.generator).split(trainer.config.batch_size):
            part=[train[i] for i in chunk.tolist()]
            logits,_=trainer.model.predict([r["policy_observation"] for r in part],device)
            labels=torch.tensor([r["action_index"] for r in part],device=device)
            loss=F.cross_entropy(logits,labels)
            trainer._optimize(loss);losses.append(float(loss.item()))
    after=evaluate_rows(trainer,val)
    # Возобновление лабораторного PPO начинает с пустым оптимизатором, без смешивания опыта.
    trainer.optimizer=torch.optim.AdamW(trainer.model.parameters(),lr=trainer.config.lr)
    provenance={"base_generation":manifest["generation"],"base_checkpoint_sha256":manifest["sha256"],
                "train":train_hashes,"validation":val_hashes,"source":source}
    trainer.last_metrics={"phase":"offline_imitation","samples":len(train),"epochs":epochs,"loss":statistics.mean(losses),
                          "validation_before":before,"validation_after":after,"provenance":provenance}
    # Новый каталог; существующий latest и поколения источника не затрагиваются.
    output.mkdir(parents=True,exist_ok=False)
    with run_lock(output):
        from .registry import atom_new
        if validation is not None:atom_new(output/"validation.json",validation)
        if inherited:atom_new(output/"inherited-tests.json",inherited)
        if explored:
            from ..sim.experiments import digest
            folder=output/"exploratory-evaluations";folder.mkdir()
            for p in explored:atom_new(folder/(digest(p)+".json"),p)
        result=save_generation(output,trainer,{"schema_version":1,"phase":"offline_imitation","source":source,
              "provenance":provenance,"records":[{"session_id":r["session_id"],"attempt":r["attempt"],
                "observation":r["policy_observation"],"action_index":r["action_index"]} for r in train]})
    return {"kind":"adaptation","source":source,"output":str(output),"manifest":result,"validation_before":before,
            "validation_after":after,"input_sent":False,"auto_promoted":False}


def test_model(root,run_dir,generation,source,device):
    with run_lock(root,busy_message="Реестр опыта занят."):
        rows,_,hashes=approved(root,source,"test")
    manifest,trainer=load_model(run_dir,generation,device)
    return {"kind":"experience_test","source":source,"checkpoint_sha256":manifest["sha256"],"generation":manifest["generation"],
            "test_provenance":hashes,"metrics":evaluate_rows(trainer,rows),"input_sent":False}
