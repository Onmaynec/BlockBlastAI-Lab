"""Цветовой классификатор: геометрические признаки и обучаемый MLP.

Стартовые цветовые ориентиры — числа, а не игровые изображения.
Модель обучается на синтетических вариациях этих ориентиров. Для точного
распознавания требуется разметка независимых реальных кадров.
"""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import cv2

# HSV OpenCV, оценка цвета внутренних областей и приблизительный радиус
# в системе 921 × 2048. Уровни 1,3,8,9,11 наблюдались на плотном поле; радиус 11 уточнён;
# уровень 10 пока не подтверждён на поле.
PALETTE = np.array([[106,161,250,30],[170,173,244,40],[10,207,253,52],[39,175,220,68],[177,68,251,79],[20,240,255,102],[5,197,253,122],[167,126,249,140],[10,149,231,155],[23,240,252,174],[46,212,180,227]], dtype=float)
NAMES = ("синий", "малиновый", "оранжевый малый", "зелёный", "светло-розовый", "оранжевый", "красный", "розовый", "коричневый", "жёлтый", "тёмно-зелёный")


def features(hsv: np.ndarray) -> np.ndarray:
    """Циклический hue (красный не разрывается на границе 0/179)."""
    hsv = np.asarray(hsv, dtype=float)
    t = hsv[..., 0] * np.pi / 90
    return np.stack((np.cos(t), np.sin(t), hsv[..., 1]/255, hsv[..., 2]/255), axis=-1)


def color_sample(image: np.ndarray, x: float, y: float, r: float) -> np.ndarray:
    h, w = image.shape[:2]
    x0, x1 = max(0, int(x-r)), min(w, int(x+r)+1)
    y0, y1 = max(0, int(y-r)), min(h, int(y+r)+1)
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Образец вне кадра.")
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx-x)**2+(yy-y)**2 <= (r*.68)**2
    pixels = cv2.cvtColor(image[y0:y1,x0:x1], cv2.COLOR_BGR2HSV)[mask]
    pixels = pixels[(pixels[:,1]>=24)&(pixels[:,2]>=100)]
    if len(pixels) < 8:
        raise ValueError("Недостаточно цветных пикселей.")
    angles = pixels[:,0] * np.pi / 90
    hue = np.arctan2(np.median(np.sin(angles)),np.median(np.cos(angles))) * 90 / np.pi % 180
    return np.array([hue,np.median(pixels[:,1]),np.median(pixels[:,2])])


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x-np.max(x,axis=-1,keepdims=True))
    return e/e.sum(axis=-1,keepdims=True)


class TinyMLP:
    def __init__(self, weights: tuple[np.ndarray,...]):
        self.w1,self.b1,self.w2,self.b2=weights

    @classmethod
    def fit(cls, hsv: np.ndarray, levels: np.ndarray, *, seed: int=42, epochs: int=300) -> "TinyMLP":
        x=features(hsv); labels=np.asarray(levels,dtype=int)-1
        if len(x)<11 or set(labels.tolist()) != set(range(11)):
            raise ValueError("Для обучения нужны образцы всех 11 классов.")
        rng=np.random.default_rng(seed)
        w1=rng.normal(0,.35,(4,32)); b1=np.zeros(32)
        w2=rng.normal(0,.18,(32,11)); b2=np.zeros(11)
        target=np.eye(11)[labels]
        # Adam, полный пакет: малый набор, детерминированное обучение.
        params=[w1,b1,w2,b2]; m=[np.zeros_like(p) for p in params]; v=[np.zeros_like(p) for p in params]
        for step in range(1,epochs+1):
            a=np.tanh(x@w1+b1); err=(softmax(a@w2+b2)-target)/len(x)
            da=(err@w2.T)*(1-a*a); grads=[x.T@da,da.sum(0),a.T@err,err.sum(0)]
            for i,(p,g) in enumerate(zip(params,grads)):
                m[i]=.9*m[i]+.1*g; v[i]=.999*v[i]+.001*g*g
                p-=.025*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
        return cls(tuple(params))

    def predict(self,hsv: np.ndarray) -> np.ndarray:
        return softmax(np.tanh(features(hsv)@self.w1+self.b1)@self.w2+self.b2)

    def save(self,path: Path) -> None:
        payload={"schema_version":1,"architecture":"color_mlp_4_32_11","weights":[p.tolist() for p in (self.w1,self.b1,self.w2,self.b2)]}
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("x",encoding="utf-8") as f:
            json.dump(payload,f,ensure_ascii=False,allow_nan=False)

    @classmethod
    def load(cls,path: Path) -> "TinyMLP":
        if path.stat().st_size>1_000_000: raise ValueError("Модель превышает лимит размера.")
        payload=json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload,dict) or payload.get("schema_version")!=1 or payload.get("architecture")!="color_mlp_4_32_11": raise ValueError("Несовместимый формат модели.")
        try:
            params=tuple(np.array(p,dtype=float) for p in payload["weights"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Некорректные веса модели.") from exc
        if [p.shape for p in params]!=[(4,32),(32,),(32,11),(11,)] or not all(np.isfinite(p).all() for p in params): raise ValueError("Некорректные веса модели.")
        return cls(params)


@lru_cache(maxsize=1)
def bootstrap() -> TinyMLP:
    rng=np.random.default_rng(42)
    data=np.repeat(PALETTE[:,:3],120,axis=0)+rng.normal(0,[3,10,9],(1320,3))
    data[:,0]%=180; data[:,1:]=np.clip(data[:,1:],0,255)
    return TinyMLP.fit(data,np.repeat(np.arange(1,12),120),epochs=220)


def classify_evidence(hsv: np.ndarray, radius: float | None, model: TinyMLP) -> tuple[int | None,float,float]:
    delta=np.abs(PALETTE[:,:3]-hsv); delta[:,0]=np.minimum(delta[:,0],180-delta[:,0])
    distance=np.sum((delta/np.array([9,33,38]))**2,axis=1)
    logits=-.5*distance
    if radius is not None:
        # Размер — вспомогательная информация, а не обязательное правило.
        logits-=.5*(np.log(radius/PALETTE[:,3])/.25)**2
    geometric=softmax(logits)
    neural=model.predict(hsv)
    combined=.72*geometric+.28*neural
    index=int(np.argmax(combined)); value=float(combined[index])
    margin=value-float(np.partition(combined,-2)[-2])
    if value<.43 or distance[index]>12: return None,value,margin
    return index+1,value,margin


def classify(hsv: np.ndarray, radius: float | None, model: TinyMLP) -> tuple[int | None,float]:
    level,confidence,_=classify_evidence(hsv,radius,model)
    return level,confidence
