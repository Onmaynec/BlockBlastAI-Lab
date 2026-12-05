"""Детектор кандидатов Fruit Merge: калибровка профиля, цвет, морфология, MLP."""
from dataclasses import replace
from pathlib import Path
import cv2
import numpy as np

from .classifier import TinyMLP, bootstrap, classify_evidence, color_sample
from .contracts import Fruit,GameState
from .ocr import read_number
from .dense import dense_candidates

REF_W,REF_H=921,2048


def decode_image(data: bytes) -> np.ndarray:
    if len(data)>32*1024*1024: raise ValueError("Изображение превышает 32 МиБ.")
    image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2])<100 or max(image.shape[:2])>8192: raise ValueError("Некорректное изображение или размер кадра.")
    return image


def load_image(path: Path) -> np.ndarray:
    if path.stat().st_size>32*1024*1024: raise ValueError("Изображение превышает 32 МиБ.")
    return decode_image(path.read_bytes())


def calibrate(image: np.ndarray) -> tuple[dict|None,float]:
    """Профиль вертикального экрана: проверка нескольких независимых якорей."""
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
    bright=(s<66)&(v>241)
    rim=bright[590:640,100:820].mean(axis=1); rim_y=int(np.argmax(rim))+590
    bottom=bright[1630:1675,100:820].mean(axis=1)
    left=bright[760:1320,5:45].mean(axis=0); right=bright[760:1320,875:916].mean(axis=0)
    # Панель счёта должна быть бордовой, а рамка бежевой, а не произвольной белой.
    panel=(s[130:230,151:770]>60)&(v[130:230,151:770]<190)&((h[130:230,151:770]<15)|(h[130:230,151:770]>165))
    background=((h[750:1100,90:830]>=14)&(h[750:1100,90:830]<=27)&(s[750:1100,90:830]>=50)&(s[750:1100,90:830]<=170)&(v[750:1100,90:830]>215))
    strengths=[float(max(rim)),float(max(bottom)),float(max(left)),float(max(right)),float(panel.mean()),float(background.mean())]
    if min(strengths[:4])<.28 or strengths[4]<.44 or strengths[5]<.08: return None,0.
    # Внутренние границы привязаны к наблюдаемой окантовке. Порог проигрыша не установлен.
    x0=int(np.argmax(left))+5+17; x1=int(np.argmax(right))+875-1
    y0=rim_y+98; y1=1656
    if x1-x0<780 or not 680<y0<740: return None,0.
    return {"x":x0,"y":y0,"width":x1-x0,"height":y1-y0,"rim_y":rim_y,"danger_y":None},round(float(np.mean(strengths[:5])),3)


def _masks(hsv: np.ndarray) -> tuple[np.ndarray,...]:
    h,s,v=cv2.split(hsv)
    return ((h>=29)&(h<=85)&(s>80), (h>=85)&(h<145)&(s>70), ((h>=145)&(s>35))|((h<=3)&(s>35)&(s<155)), (h<=12)&(s>140)&(v>120), (h>=11)&(h<=29)&(s>180), (h>=4)&(h<=20)&(s>75)&(v<225)&(v>65))


def candidates(image: np.ndarray, roi: tuple[int,int,int,int], model: TinyMLP, *, board: bool=False, min_radius: float=20, max_radius: float=240, radius_hint: bool=False) -> tuple[list[Fruit],int]:
    x0,y0,x1,y1=roi; crop=image[y0:y1,x0:x1]; hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    proposals=[]; unresolved=[]
    for mask in _masks(hsv):
        m=mask.astype(np.uint8)*255
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9) if board else (5,5))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,kernel)
        m=cv2.morphologyEx(m,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5) if board else (3,3)))
        contours,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area=cv2.contourArea(c); (x,y),r=cv2.minEnclosingCircle(c); x+=x0;y+=y0
            if not min_radius<=r<=max_radius or area<np.pi*min_radius**2*.40: continue
            fill=area/(np.pi*r*r); _,_,w,h=cv2.boundingRect(c)
            if fill<.55 or min(w,h)/max(w,h)<.62:
                if area>np.pi*min_radius**2*.8: unresolved.append((x,y,r))
                continue
            try: color=color_sample(image,x,y,r)
            except ValueError: continue
            level,prob,margin=classify_evidence(color,r if board or radius_hint else None,model)
            confidence=round(float(prob*min(1,fill/.80)),3)
            if level is None: confidence=min(confidence,.42)
            proposals.append(Fruit(level,round(x,2),round(y,2),round(r,2),confidence,
                                   class_confidence=round(prob,3),class_margin=round(margin,3),geometry_support=round(fill,3),evidence_kind="contour"))
    # Один объект может быть виден сразу в двух масках. Не выдаём дубликат.
    kept=[]
    for fruit in sorted(proposals,key=lambda f:(f.confidence,f.radius),reverse=True):
        if not any((fruit.x-a.x)**2+(fruit.y-a.y)**2 < (.65*max(fruit.radius,a.radius))**2 for a in kept): kept.append(fruit)
    unresolved_count=sum(not any((x-f.x)**2+(y-f.y)**2 < (f.radius*1.15)**2 for f in kept) for x,y,r in unresolved)
    return sorted(kept,key=lambda f:(f.y,f.x)),unresolved_count


def analyze(image: np.ndarray, model: TinyMLP|None=None) -> GameState:
    height,width=image.shape[:2]
    if not .425<=width/height<=.475:
        return GameState("unknown",width,height,warnings=("Непроверенные пропорции кадра; нужен вертикальный экран телефона.",))
    normalized=cv2.resize(image,(REF_W,REF_H),interpolation=cv2.INTER_AREA if width>REF_W else cv2.INTER_LINEAR)
    board,quality=calibrate(normalized)
    if board is None: return GameState("unknown",width,height,warnings=("Якоря игрового экрана не подтверждены.",))
    model=model or bootstrap(); warnings=[]
    fruits,unresolved=dense_candidates(normalized,(max(0,board['x']-21),board['y']-19,min(REF_W,board['x']+board['width']+12),min(REF_H,board['y']+board['height']+9)),model,_masks)
    if unresolved: warnings.append(f"Неоднозначные компоненты внутри поля: {unresolved}.")
    current,_=candidates(normalized,(30,500,890,699),model,min_radius=28,max_radius=105,radius_hint=True)
    current=[f for f in current if abs(f.y-board['rim_y'])<65]
    active=current[0] if len(current)==1 else None
    if active is None or active.level is None: warnings.append("Текущий фрукт не подтверждён.")
    queue,_=candidates(normalized,(550,300,921,396),model,min_radius=19,max_radius=50)
    queue=sorted((f for f in queue if 315<=f.y<=367),key=lambda f:f.x)
    if not queue: warnings.append("Очередь следующего фрукта не подтверждена.")
    if any(f.level is None for f in (*fruits,*queue)): warnings.append("Есть объекты неизвестного уровня.")
    if any(f.confidence<.60 for f in (*fruits,*queue,*((active,) if active else ()))): warnings.append("Есть объекты с низкой оценкой уверенности.")
    score,score_conf=read_number(normalized[182:228,151:459]); record,record_conf=read_number(normalized[182:228,462:770],record=True)
    if score is None: warnings.append("Счёт не удалось надёжно прочитать.")
    if record is None: warnings.append("Рекорд не удалось надёжно прочитать.")
    sx,sy=width/REF_W,height/REF_H
    def scaled(f: Fruit) -> Fruit:
        return replace(f,x=round(f.x*sx,2),y=round(f.y*sy,2),radius=round(f.radius*(sx+sy)/2,2))
    b={k:(round(v*(sx if k in ('x','width') else sy)) if v is not None else None) for k,v in board.items()}
    evidence=[quality]+[f.confidence for f in fruits+queue]+([active.confidence] if active else [])
    confidence=round(float(min(evidence)),3)
    return GameState("fruit_merge_candidate",width,height,b,tuple(scaled(f) for f in fruits),scaled(active) if active else None,tuple(scaled(f) for f in queue),score,record,score_conf,record_conf,confidence,warnings=tuple(warnings),anchor_confidence=quality)


def overlay(image: np.ndarray,state: GameState) -> np.ndarray:
    out=image.copy()
    if state.board:
        b=state.board; cv2.rectangle(out,(b['x'],b['y']),(b['x']+b['width'],b['y']+b['height']),(255,210,40),2)
    for f in (*state.fruits,*state.next_queue,*((state.current,) if state.current else ())):
        x,y,r=round(f.x),round(f.y),round(f.radius); color=(80,220,80) if f.level and f.confidence>=.60 else (0,160,255)
        cv2.circle(out,(x,y),r,color,2); cv2.putText(out,f"L{f.level or '?'} {f.confidence:.2f}",(max(0,x-r),max(18,y-r)),cv2.FONT_HERSHEY_SIMPLEX,.55,color,2,cv2.LINE_AA)
    return out
