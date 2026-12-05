"""Маскированный Object Transformer для множества частиц и очереди."""
from dataclasses import asdict, dataclass
import math
import torch
from torch import nn
from ..sim.environment import ArenaConfig

DEFAULT_RADII=ArenaConfig().radii


@dataclass(frozen=True,slots=True)
class ModelConfig:
    width: int=64
    heads: int=4
    layers: int=2
    action_bins: int=41
    max_rank: int=20
    max_queue: int=16

    def __post_init__(self):
        if any(type(x) is not int for x in asdict(self).values()) or not 16<=self.width<=256 or not 1<=self.heads<=8 or self.width%self.heads or not 1<=self.layers<=6 or not 3<=self.action_bins<=129 or not 11<=self.max_rank<=20 or not 5<=self.max_queue<=16:
            raise ValueError("Некорректная архитектура Object Transformer.")


def encode(obs, config: ModelConfig):
    """Токены: глобальный контекст, текущий, упорядоченная очередь, множество тел."""
    w,h=float(obs["width"]),float(obs["height"])
    features=[];ranks=[];roles=[];orders=[]
    def add(role,rank,order,values):
        if not 0<=rank<=config.max_rank or not 0<=order<=config.max_queue:
            raise ValueError("Ранг или длина очереди вне архитектуры.")
        features.append(values);ranks.append(rank);roles.append(role);orders.append(order)
    add(1,0,0,[w,h,obs["danger_y"]/h,obs["occupancy"],obs["stack_height"]/h,math.log1p(obs["score"])/10,obs["turn"]/160, len(obs["particles"])/80])
    radius=float(obs["current_radius"] if "current_radius" in obs else DEFAULT_RADII[obs["current"]-1])
    if not math.isfinite(radius) or not 0<radius<w/2:raise ValueError("Некорректный радиус текущей частицы.")
    add(3,obs["current"],0,[0.,0.,radius/w,0.,0.,0.,0.,0.])
    for i,rank in enumerate(obs["next_queue"],1):
        add(4,rank,i,[0.]*8)
    for p in obs["particles"]:
        add(2,p["rank"],0,[p["x"]/w,p["y"]/h,p["radius"]/w,p["vx"]/w,p["vy"]/h,0.,0.,0.])
    if not all(math.isfinite(v) for row in features for v in row):
        raise ValueError("Неконечные признаки состояния.")
    # Общие геометрические признаки кандидатных действий. Они не содержат
    # экспертного решения или оценки heuristic: веса учатся выбирать сами.
    candidates=[]
    for i in range(config.action_bins):
        u=i/(config.action_bins-1);x=radius+u*(w-2*radius);landing=h-radius;hit=None
        for p in obs["particles"]:
            rr=radius+p["radius"];dx=abs(p["x"]-x)
            if dx<rr:
                y=p["y"]-math.sqrt(max(0.,rr*rr-dx*dx))
                if y<landing:landing=y;hit=p
        candidates.append([u,landing/h,hit["rank"]/config.max_rank if hit else 0.,
                           float(hit is not None and hit["rank"]==obs["current"]),
                           abs(hit["x"]-x)/(radius+hit["radius"]) if hit else 0.,
                           float(landing<radius),float(hit is not None),abs(u-.5)])
    return features,ranks,roles,orders,candidates


def batch_observations(observations,config,device):
    if not observations:raise ValueError("Пустой пакет.")
    rows=[encode(obs,config) for obs in observations]
    n=len(rows);length=max(len(row[0]) for row in rows)
    # Padding имеет роль 0 и исключён из attention.
    features=torch.zeros((n,length,8),dtype=torch.float32)
    ranks=torch.zeros((n,length),dtype=torch.long)
    roles=torch.zeros_like(ranks);orders=torch.zeros_like(ranks)
    actions=torch.tensor([row[4] for row in rows],dtype=torch.float32)
    for i,(f,r,t,o,_) in enumerate(rows):
        size=len(f)
        features[i,:size]=torch.tensor(f,dtype=torch.float32)
        ranks[i,:size]=torch.tensor(r,dtype=torch.long)
        roles[i,:size]=torch.tensor(t,dtype=torch.long)
        orders[i,:size]=torch.tensor(o,dtype=torch.long)
    return tuple(x.to(device) for x in (features,ranks,roles,orders,actions))


class ObjectTransformer(nn.Module):
    def __init__(self,config=None):
        super().__init__()
        self.config=config or ModelConfig()
        c=self.config
        self.numeric=nn.Sequential(nn.Linear(8,c.width),nn.GELU(),nn.Linear(c.width,c.width))
        self.rank=nn.Embedding(c.max_rank+1,c.width,padding_idx=0)
        self.role=nn.Embedding(5,c.width,padding_idx=0)
        self.order=nn.Embedding(c.max_queue+1,c.width,padding_idx=0)
        layer=nn.TransformerEncoderLayer(c.width,c.heads,dim_feedforward=2*c.width,dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.encoder=nn.TransformerEncoder(layer,c.layers,enable_nested_tensor=False)
        self.norm=nn.LayerNorm(c.width)
        self.action_encoder=nn.Sequential(nn.Linear(8,c.width),nn.GELU(),nn.Linear(c.width,c.width))
        self.action_attention=nn.MultiheadAttention(c.width,c.heads,batch_first=True,dropout=0.)
        self.action_norm=nn.LayerNorm(c.width)
        self.policy=nn.Sequential(nn.Linear(c.width+8,c.width),nn.GELU(),nn.Linear(c.width,1))
        self.value=nn.Linear(c.width,1)

    def forward(self,features,ranks,roles,orders,actions):
        x=self.numeric(features)+self.rank(ranks)+self.role(roles)+self.order(orders)
        memory=self.encoder(x,src_key_padding_mask=roles.eq(0))
        pooled=self.norm(memory[:,0])
        queries=self.action_encoder(actions)+pooled.unsqueeze(1)
        context,_=self.action_attention(queries,memory,memory,key_padding_mask=roles.eq(0),need_weights=False)
        hidden=self.action_norm(queries+context)
        return self.policy(torch.cat((hidden,actions),dim=-1)).squeeze(-1),self.value(pooled).squeeze(-1)

    def predict(self,observations,device):
        return self(*batch_observations(observations,self.config,device))

    def action(self,index):
        if type(index) is not int or not 0<=index<self.config.action_bins:raise ValueError("Некорректное действие.")
        return index/(self.config.action_bins-1)
