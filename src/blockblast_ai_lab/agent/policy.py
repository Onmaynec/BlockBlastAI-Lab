"""Замороженная модель, геометрический фильтр, один план сброса."""
import math
from .state import UnsafeState,to_policy_observation


class Policy:
    def __init__(self,run_dir,generation,device_name,threads):
        try:import torch
        except ImportError as exc:raise ValueError("Для агента нужна установленная сборка PyTorch.") from exc
        from ..learning.checkpoints import load_checkpoint
        from ..learning.lab import history
        from ..learning.model import ModelConfig,ObjectTransformer
        from ..learning.trainer import select_device
        if not 1<=threads<=16:raise ValueError("Потоки: 1–16.")
        torch.set_num_threads(threads)
        device,warning=select_device(device_name)
        if generation=="best":
            best=history(run_dir,1)["best"]
            if best is None:raise ValueError("Нет проверенного лучшего поколения. Используйте latest или номер.")
            generation=best["generation"]
        elif generation=="latest":generation=None
        else:
            try:generation=int(generation)
            except ValueError as exc:raise ValueError("Поколение: latest, best или номер.") from exc
        manifest,state=load_checkpoint(run_dir,generation)
        self.model=ObjectTransformer(ModelConfig(**state["model_config"])).to(device)
        self.model.load_state_dict(state["model"],strict=True)
        self.model.eval()
        if any(not bool(torch.isfinite(p).all()) for p in self.model.parameters()):raise ValueError("Неконечные веса модели.")
        self.torch=torch;self.device=device;self.warning=warning
        self.identity={"generation":manifest["generation"],"sha256":manifest["sha256"],"device":str(device),"action_bins":self.model.config.action_bins}

    def plan(self,state,turn,min_confidence,gesture):
        obs=to_policy_observation(state,turn,min_confidence)
        with self.torch.inference_mode():
            logits,value=self.model.predict([obs],self.device)
            if not bool(self.torch.isfinite(logits).all()) or not bool(self.torch.isfinite(value).all()):
                raise UnsafeState("Нейросеть вернула неконечные значения.")
            scores=logits[0].cpu().tolist()
            probabilities=logits[0].softmax(-1).cpu().tolist()
        return choose_plan(state,obs,scores,probabilities,float(value.item()),gesture,self.identity)


def choose_plan(state,obs,logits,probabilities,value,gesture,identity):
    """Отсекает предполагаемое блокирование спавна по прямой траектории."""
    b=state.board;w=b["width"];radius=obs["current_radius"];h=obs["height"]
    if len(logits)<2 or len(logits)!=len(probabilities) or not all(math.isfinite(v) for v in (*logits,*probabilities,value)):
        raise UnsafeState("Некорректный выход политики.")
    margin=max(4,round(w*.005));lo=math.ceil(b["x"]+state.current.radius+margin);hi=math.floor(b["x"]+w-state.current.radius-margin)
    if lo>hi:raise UnsafeState("Нет допустимой горизонтальной координаты.")
    candidates=[]
    for i,logit in enumerate(logits):
        u=i/(len(logits)-1);x_px=min(hi,max(lo,round(b["x"]+(radius+u*(1-2*radius))*w)))
        x=(x_px-b["x"])/w;landing=h-radius;hit=None
        for p in obs["particles"]:
            rr=radius+p["radius"];dx=abs(x-p["x"])
            if dx<rr:
                y=p["y"]-math.sqrt(max(0.,rr*rr-dx*dx))
                if y<landing:landing=y;hit=p["rank"]
        if landing<radius+margin/w:continue
        row={"index":i,"u":u,"x":x_px,"landing_y_proxy":round(landing,4),"hit_rank_proxy":hit,
             "policy_probability":probabilities[i],"logit":logit}
        candidates.append(row)
    if not candidates:raise UnsafeState("Геометрический фильтр не нашёл свободного сброса.")
    candidates.sort(key=lambda c:(-c["logit"],abs(c["u"]-.5),c["index"]))
    best=candidates[0];y=b["y"]+max(8,round(b["height"]*.02));start=None
    if gesture=="swipe":
        start=(round(state.current.x),round(state.current.y));y=start[1]
    elif gesture!="tap":raise ValueError("Неизвестный жест.")
    return {"model":identity,"action_index":best["index"],"u":best["u"],"x":best["x"],"y":y,"start":start,"gesture":gesture,
            "policy_probability":best["policy_probability"],"value":value,"safe_candidates":len(candidates),"top_candidates":candidates[:3],
            "assumptions":["Неизвестный порог проигрыша: proxy 0.14.","Номер хода — счётчик локальной сессии.","Прямая траектория — приближённая, не прогноз физики."]}
