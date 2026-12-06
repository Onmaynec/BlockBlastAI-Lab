"""Ограниченный OCR цифрового табло; не угадывает неподтверждённые цифры."""
from functools import lru_cache
import cv2
import numpy as np


def normalize(mask: np.ndarray) -> np.ndarray:
    points=cv2.findNonZero(mask)
    if points is None: raise ValueError("Пустая цифра.")
    x,y,w,h=cv2.boundingRect(points)
    out=np.zeros((44,40),np.uint8)
    width=max(1,min(36,round(w*36/h)))
    digit=cv2.resize(mask[y:y+h,x:x+w],(width,36),interpolation=cv2.INTER_AREA)>127
    out[4:40,(40-width)//2:(40-width)//2+width]=digit
    return out


def holes(mask: np.ndarray) -> int:
    count,labels,stats,_=cv2.connectedComponentsWithStats((mask==0).astype(np.uint8),connectivity=8)
    outer=set(np.concatenate((labels[0],labels[-1],labels[:,0],labels[:,-1])).tolist())
    return sum(i not in outer and stats[i,cv2.CC_STAT_AREA]>=9 for i in range(1,count))


@lru_cache(maxsize=1)
def templates() -> list[tuple[int,np.ndarray,int]]:
    result=[]
    for number in range(10):
        for font in (cv2.FONT_HERSHEY_SIMPLEX,cv2.FONT_HERSHEY_DUPLEX,cv2.FONT_HERSHEY_COMPLEX,cv2.FONT_HERSHEY_TRIPLEX):
            for thickness in (3,5,7):
                mask=np.zeros((100,100),np.uint8)
                cv2.putText(mask,str(number),(9,76),font,2.4,255,thickness,cv2.LINE_8)
                standard=normalize(mask)
                result.append((number,standard,holes(standard)))
    # Овальная нулевая цифра без диагонального штриха.
    for thickness in (9,12,16,19):
        mask=np.zeros((100,100),np.uint8)
        cv2.ellipse(mask,(50,50),(20,32),0,0,360,255,thickness,cv2.LINE_8)
        standard=normalize(mask); result.append((0,standard,holes(standard)))
    # Без нижней засечки: наклонный вход и вертикальный штрих.
    # Геометрические варианты шрифта, не вырезки из игровых кадров.
    for width in (10, 13, 16):
        for slant in (10, 15, 20):
            mask=np.zeros((100,100),np.uint8)
            cv2.rectangle(mask,(48,20),(48+width,82),255,-1)
            cv2.fillConvexPoly(mask,np.array([[48,20],[48+width,20],
                [48+width,20+width],[48-slant,38+width//2],
                [48-slant,38],[48,20]],np.int32),255)
            standard=normalize(mask)
            result.append((1,standard,holes(standard)))
    return result


def read_number(image: np.ndarray, *, record: bool=False) -> tuple[int|None,float]:
    hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV); h,s,v=cv2.split(hsv)
    mask=((h>=75)&(h<=110)&(s>60)&(v>140)) if record else ((h>=8)&(h<=40)&(s<100)&(v>190))
    mask=mask.astype(np.uint8)*255
    # Вертикальное замыкание устраняет разрывы штрихов, не склеивая
    # соседние цифры по горизонтали (особенно узкие промежутки между 4 и 0).
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((3,1),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    boxes=sorted([cv2.boundingRect(c) for c in contours if cv2.contourArea(c)>25], key=lambda b:b[0])
    if not boxes or len(boxes)>9: return None,0.0
    values=[]; scores=[]
    for x,y,w,h in boxes:
        if h<15 or h>image.shape[0] or w<3 or w/h>1.0: return None,0.0
        digit=normalize(mask[y:y+h,x:x+w]); matching={i:0. for i in range(10)}
        topology=holes(digit)
        for number,template,n_holes in templates():
            if topology!=n_holes: continue
            # Dice с ограниченным допуском на толщину штриха.
            score=2*np.count_nonzero(digit&template)/max(1,np.count_nonzero(digit)+np.count_nonzero(template))
            matching[number]=max(matching[number],score)
        ranked=sorted(matching,key=matching.get,reverse=True); first,second=ranked[:2]; confidence=matching[first]
        if confidence<.67 or confidence-matching[second]<.025: return None,float(confidence)
        values.append(str(first)); scores.append(confidence)
    return int(''.join(values)),float(min(scores))
