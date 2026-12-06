"""Версионированный профиль и консервативная геометрическая калибровка.

Прямоугольник контента задаётся в исходных пикселях. Якоря и ROI измеряются
в нормализованном пространстве; неизвестные конфигурации не угадываются.
"""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ScreenProfile:
    id: str = "portrait-9x20"
    version: int = 1
    width: int = 921
    height: int = 2048
    min_aspect: float = .425
    max_aspect: float = .475


PROFILE = ScreenProfile()
LETTERBOX_PROFILE = ScreenProfile(id="portrait-9x20-letterbox")


def content_bounds(image):
    """Только почти чёрные полосы, прилегающие к внешнему краю."""
    h, w = image.shape[:2]
    black = image.max(axis=2) <= 16
    rows = black.mean(axis=1) >= .995
    columns = black.mean(axis=0) >= .995

    def edges(flags):
        valid = np.flatnonzero(~flags)
        if not len(valid):
            return 0, len(flags)
        return int(valid[0]), int(valid[-1]) + 1

    y0, y1 = edges(rows)
    x0, x1 = edges(columns)
    # Не принимаем тёмный/обрезанный экран за произвольный viewport.
    if y1-y0 < .65*h or x1-x0 < .65*w or (y1-y0 < 100 or x1-x0 < 100):
        return None
    return x0, y0, x1-x0, y1-y0


def normalize(image):
    bounds = content_bounds(image)
    if bounds is None:
        return None, None, "content_missing"
    x, y, w, h = bounds
    if not PROFILE.min_aspect <= w/h <= PROFILE.max_aspect:
        return None, bounds, "unsupported_aspect"
    resized = cv2.resize(image[y:y+h, x:x+w], (PROFILE.width, PROFILE.height),
                         interpolation=cv2.INTER_AREA if w > PROFILE.width else cv2.INTER_LINEAR)
    return resized, bounds, None


def anchors(image):
    h, s, v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
    bright = (s < 66) & (v > 241)
    rim = bright[590:640,100:820].mean(axis=1)
    bottom = bright[1630:1675,100:820].mean(axis=1)
    left = bright[760:1320,5:45].mean(axis=0)
    right = bright[760:1320,875:916].mean(axis=0)
    panel = (s[130:230,151:770]>60)&(v[130:230,151:770]<190)&((h[130:230,151:770]<15)|(h[130:230,151:770]>165))
    region = np.s_[750:1100,90:830]
    background = (h[region]>=14)&(h[region]<=27)&(s[region]>=50)&(s[region]<=170)&(v[region]>215)
    strengths = dict(zip(("rim", "bottom", "left", "right", "score_panel", "background"),
                         map(float, (max(rim),max(bottom),max(left),max(right),panel.mean(),background.mean()))))
    thresholds = dict.fromkeys(("rim","bottom","left","right"), .28)
    thresholds.update(score_panel=.44, background=.08)
    failures = [key for key, limit in thresholds.items() if strengths[key] < limit]
    diagnostic = {"anchors": {key: round(value, 3) for key,value in strengths.items()},
                  "failed_anchors": failures}
    if failures:
        return None, 0., diagnostic
    rim_y = int(np.argmax(rim))+590
    x0 = int(np.argmax(left))+5+17
    x1 = int(np.argmax(right))+875-1
    y0 = rim_y+98
    y1 = int(np.argmax(bottom))+1630+1
    if x1-x0 < 780 or not 680 < y0 < 740 or not .9 < (y1-y0)/(x1-x0) < 1.3:
        diagnostic["failed_anchors"] = ["board_geometry"]
        return None, 0., diagnostic
    board = {"x":x0,"y":y0,"width":x1-x0,"height":y1-y0,"rim_y":rim_y,"danger_y":None}
    quality = round(float(np.mean(list(strengths.values())[:5])),3)
    return board, quality, diagnostic


def possible_overlay(image, board):
    """Крупная нейтральная прямоугольная область поверх поля — причина отказа,
    но не доказательство конкретного меню, рекламы или паузы.
    """
    x,y,w,h = (board[k] for k in ("x","y","width","height"))
    crop = image[y:y+h,x:x+w]
    _, s, v = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    mask = ((s < 32) & ((v < 210) | (v > 245))).astype(np.uint8)*255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        _,_,cw,ch = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        if cw >= .32*w and ch >= .07*h and area >= .035*w*h and area/(cw*ch) >= .87:
            return True
    return False
