"""Разделение соприкасающихся цветовых компонентов и проверка окружностей."""
import math
import cv2
import numpy as np

from .classifier import PALETTE, TinyMLP, classify, classify_evidence, color_sample
from .contracts import Fruit


def refine_circle(edges: np.ndarray, x: float, y: float, inscribed: float, expected: float):
    """Поиск по сетке около вписанного круга, оценка поддержки границы."""
    if not expected*.43 <= inscribed <= expected*1.35:
        return None
    radii=np.arange(max(inscribed*.9,expected*.79),expected*1.23+1,max(1.5,expected*.035))
    offsets=np.arange(-expected*.36,expected*.36+1,max(2,expected*.045))
    if not len(radii):
        return None
    dy,dx,rr=np.meshgrid(offsets,offsets,radii,indexing="ij")
    xx=x+dx.ravel()
    yy=y+dy.ravel()
    rr=rr.ravel()
    phi=np.linspace(0,2*np.pi,72,endpoint=False)
    px=np.rint(xx[:,None]+rr[:,None]*np.cos(phi)).astype(int)
    py=np.rint(yy[:,None]+rr[:,None]*np.sin(phi)).astype(int)
    valid=(px>=0)&(px<edges.shape[1])&(py>=0)&(py<edges.shape[0])
    dist=edges[py.clip(0,edges.shape[0]-1),px.clip(0,edges.shape[1]-1)]
    support=((dist<max(2.5,expected*.017))&valid).mean(axis=1)
    quality=support-.05*np.abs(rr/expected-1)-.045*np.hypot(xx-x,yy-y)/expected
    best=int(np.argmax(quality))
    return float(xx[best]),float(yy[best]),float(rr[best]),float(support[best])


def dense_candidates(image: np.ndarray, roi: tuple[int,int,int,int], model: TinyMLP, masks) -> tuple[list[Fruit],int]:
    x0,y0,x1,y1=roi
    crop=image[y0:y1,x0:x1]
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    # Граница может проявляться в яркости или насыщенности.
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    def edge(channel):
        return cv2.Canny(cv2.GaussianBlur(channel,(5,5),.8),35,85)
    edges=edge(gray)|edge(hsv[:,:,1])
    distance=cv2.distanceTransform((edges==0).astype(np.uint8),cv2.DIST_L2,5)
    proposals=[]
    foreground=np.zeros(gray.shape,np.uint8)
    seeds=[]
    for mask in masks(hsv):
        binary=mask.astype(np.uint8)*255
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
        binary=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        filled=np.zeros_like(binary)
        cv2.drawContours(filled,[c for c in contours if cv2.contourArea(c)>1400],-1,255,-1)
        foreground|=filled
        d=cv2.distanceTransform(filled,cv2.DIST_L2,5)
        peaks=(d==cv2.dilate(d,np.ones((25,25),np.uint8)))&(d>=23)
        _,_,_,centers=cv2.connectedComponentsWithStats(peaks.astype(np.uint8))
        for center in centers[1:]:
            x,y=map(round,center)
            r=float(d[y,x])
            if r>=23:
                seeds.append((r,x,y))
    # Ограничение работы на повреждённом/случайном кадре.
    overflow=len(seeds)>160
    for r,x,y in sorted(seeds,reverse=True)[:160]:
        # Убираем повторные максимумы внутри уже принятого объекта.
        if any(math.hypot(x+x0-f.x,y+y0-f.y)<f.radius*.55 for _,f in proposals):
            continue
        try:
            color=color_sample(crop,x,y,r)
            level,prob=classify(color,r,model)
            if level is None:
                continue
            fitted=refine_circle(distance,x,y,r,PALETTE[level-1,3])
            if fitted is None:
                continue
            xx,yy,rr,support=fitted
            known,prob,margin=classify_evidence(color_sample(crop,xx,yy,rr),rr,model)
        except ValueError:
            continue
        if known!=level or support<.48:
            continue
        # Не принимайте окружность, если центр/радиус вышли за область разумного размера.
        if not (0<=xx<crop.shape[1] and 0<=yy<crop.shape[0]):
            continue
        confidence=round(float(prob*min(1,support/.75)),3)
        score=confidence*.55+support*.45
        proposals.append((score,Fruit(level,round(xx+x0,2),round(yy+y0,2),round(rr,2),confidence,
                                     class_confidence=round(prob,3),class_margin=round(margin,3),
                                     geometry_support=round(support,3),evidence_kind="circle")))
    kept=[]
    conflicts=0
    for _,f in sorted(proposals,key=lambda item:item[0],reverse=True):
        # Одинаковые кандидаты или физически несовместимые сильные пересечения.
        overlaps=[a for a in kept if math.hypot(f.x-a.x,f.y-a.y)<max(.58*max(f.radius,a.radius),.76*(f.radius+a.radius))]
        if overlaps:
            # Не выдаём подавленную физически несовместимую гипотезу за чистое поле.
            # Близкие центры одного класса — дубликаты; другой класс или явно иной
            # центр оставляют неопределённость даже при покрытии цветовой маски.
            if any(f.level!=a.level or math.hypot(f.x-a.x,f.y-a.y)>=.58*max(f.radius,a.radius) for a in overlaps):
                conflicts+=1
            continue
        kept.append(f)
    # Незакрытые области, включая неудавшиеся разделения, остаются предупреждением.
    for f in kept:
        cv2.circle(foreground,(round(f.x-x0),round(f.y-y0)),round(f.radius*1.12)+3,0,-1)
    # Края контейнера и тонкие следы прицеливания не считаются фруктами.
    foreground[:5]=foreground[-5:]=0
    foreground[:,:12]=foreground[:,-12:]=0
    _,_,stats,_=cv2.connectedComponentsWithStats(foreground)
    unresolved=sum(int(s[cv2.CC_STAT_AREA])>=1350 and min(s[cv2.CC_STAT_WIDTH],s[cv2.CC_STAT_HEIGHT])>=22 for s in stats[1:])
    return sorted(kept,key=lambda f:(f.y,f.x)),int(unresolved)+int(overflow)+conflicts
