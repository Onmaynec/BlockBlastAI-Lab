"""Диагностический чертёж собственной арены: простые круги и номера."""
from pathlib import Path
import cv2
import numpy as np


def write_render(path: Path, observation: dict):
    if path.suffix.lower()!=".png":raise ValueError("Чертёж сохраняется как PNG.")
    scale=500; margin=45
    w=round(observation["width"]*scale);h=round(observation["height"]*scale)
    image=np.full((h+2*margin+42,w+2*margin,3),(30,28,26),dtype=np.uint8)
    cv2.rectangle(image,(margin,margin),(margin+w,margin+h),(128,117,105),2)
    y=margin+round(observation["danger_y"]*scale)
    for x in range(margin,margin+w,18):
        cv2.line(image,(x,y),(min(x+10,margin+w),y),(90,90,220),2)
    palette=[(147,179,99),(204,163,91),(203,130,123),(197,104,181),(140,129,233),(99,160,242),(108,200,215),(126,214,144),(210,201,97),(228,158,142),(223,223,223)]
    for p in observation["particles"]:
        x=margin+round(p["x"]*scale);y=margin+round(p["y"]*scale);r=max(2,round(p["radius"]*scale))
        cv2.circle(image,(x,y),r,palette[(p["rank"]-1)%len(palette)],2,cv2.LINE_AA)
        label=str(p["rank"]);size=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,.6,1)[0]
        cv2.putText(image,label,(x-size[0]//2,y+size[1]//2),cv2.FONT_HERSHEY_SIMPLEX,.6,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(image,"PARTICLE ARENA / "+str(observation["turn"]),(margin,29),cv2.FONT_HERSHEY_SIMPLEX,.63,(230,230,230),1,cv2.LINE_AA)
    cv2.putText(image,f"SCORE {observation['score']} | NEXT {observation['current']}",(margin,h+margin+32),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
    ok,data=cv2.imencode(".png",image)
    if not ok:raise ValueError("Не удалось создать PNG.")
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("xb") as file:file.write(data.tobytes())
