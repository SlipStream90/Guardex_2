"""End-to-end: image in, labelled instances out, with timings."""
from __future__ import annotations

import time

import cv2
import numpy as np

from .config import Config
from .exemplars import ExemplarSet, _resize
from .classify import Detection, classify, nms
from . import features as F
from . import imaging as I
from . import propose as P


class Result:
    def __init__(self):
        self.dets: list[Detection] = []
        self.timings: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.image: np.ndarray | None = None
        self.debug: dict = {}


def run(path_or_image, es: ExemplarSet, cfg: Config) -> Result:
    res = Result()
    t_all = time.perf_counter()

    t = time.perf_counter()
    bgr = cv2.imread(path_or_image) if isinstance(path_or_image, str) else path_or_image
    if bgr is None:
        raise FileNotFoundError(f"cannot read image: {path_or_image}")
    bgr = _resize(bgr, cfg.image.long_side)
    if cfg.image.normalise_illuminant:
        bgr = I.shades_of_grey(bgr, cfg.image.norm_p)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    valid = I.valid_colour_mask(bgr, cfg)
    res.timings["prepare_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    cands, dbg = P.proposals(bgr, lab, cfg, valid, es)
    res.timings["propose_ms"] = (time.perf_counter() - t) * 1000
    res.debug = dbg
    res.debug["n_candidates"] = len(cands)

    t = time.perf_counter()
    ctx = F.context(bgr, gray, cfg)
    raw: list[Detection] = []
    for c in cands:
        d = F.describe(bgr, lab, gray, c.region, valid, cfg, ctx)
        if d is None:
            continue
        cls, conf, d1, d2 = classify(d, es, cfg)
        if cls != "unknown" and conf < cfg.classify.min_conf:
            cls, conf = "unknown", 0.0
        if cls in es.negatives:
            cls = "other"
        raw.append(Detection(c.bbox, cls, conf, d1, d2, c.source, c.region))
    res.timings["describe_classify_ms"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    # unknowns are suppressed by confident detections but never suppress one
    named = [d for d in raw if d.cls not in ("unknown", "other")]
    kept = nms(named, cfg.classify.nms_iou, cfg.classify.nms_containment)
    unk = [d for d in raw if d.cls in ("unknown", "other")]
    from .classify import _mask_overlap
    for u in unk:
        if all(_mask_overlap(u, k)[0] < cfg.classify.nms_iou
               and _mask_overlap(u, k)[1] < cfg.classify.nms_containment for k in kept):
            kept.append(u)
    res.timings["nms_ms"] = (time.perf_counter() - t) * 1000

    res.dets = kept
    res.image = bgr
    for d in kept:
        res.counts[d.cls] = res.counts.get(d.cls, 0) + 1
    for c in es.classes:
        if c not in es.negatives:
            res.counts.setdefault(c, 0)
    res.timings["total_ms"] = (time.perf_counter() - t_all) * 1000
    return res
