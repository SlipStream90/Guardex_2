"""Annotated output. Every instance boxed, labelled with class and confidence."""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config

COLOURS = {"apple": (60, 60, 230), "orange": (0, 150, 255),
           "unknown": (160, 160, 160), "other": (190, 120, 190)}


def draw(bgr: np.ndarray, dets, cfg: Config, counts: dict | None = None) -> np.ndarray:
    im = bgr.copy()
    for d in dets:
        if d.cls in ("unknown", "other") and not cfg.out.draw_unknown:
            continue
        x0, y0, x1, y1 = d.bbox
        c = COLOURS.get(d.cls, (200, 200, 200))
        dashed = d.cls in ("unknown", "other")
        if dashed:
            for i in range(x0, x1, 10):
                cv2.line(im, (i, y0), (min(i + 5, x1), y0), c, 2)
                cv2.line(im, (i, y1 - 1), (min(i + 5, x1), y1 - 1), c, 2)
            for j in range(y0, y1, 10):
                cv2.line(im, (x0, j), (x0, min(j + 5, y1)), c, 2)
                cv2.line(im, (x1 - 1, j), (x1 - 1, min(j + 5, y1)), c, 2)
        else:
            cv2.rectangle(im, (x0, y0), (x1, y1), c, 2)
        txt = d.cls if d.cls in ("unknown", "other") else f"{d.cls} {d.conf:.2f}"
        fs = cfg.out.font_scale
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y0 - 4 if y0 - th - 6 >= 0 else y1 + th + 4
        cv2.rectangle(im, (x0, ty - th - 4), (x0 + tw + 6, ty + 3), c, -1)
        cv2.putText(im, txt, (x0 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 1,
                    cv2.LINE_AA)

    if counts:
        lines = [f"{k}: {v}" for k, v in counts.items()]
        pad = 6
        h = 18 * len(lines) + 2 * pad
        w = 160
        cv2.rectangle(im, (0, 0), (w, h), (0, 0, 0), -1)
        for i, t in enumerate(lines):
            cv2.putText(im, t, (pad, pad + 14 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return im
