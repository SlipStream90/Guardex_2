"""What is it, and how sure are we? - the decision stage.

Nearest-exemplar in descriptor space, with two independent gates before any
class is asserted:

* an **absolute** gate - the best exemplar must actually be close. A region
  that looks like nothing in the bank is ``unknown``, not 'the least bad class'.
* a **margin** gate - the best class must beat the runner-up by enough. A red
  apple and an orange sit close together, and a region that is genuinely
  between them should say so rather than pick a side on noise.

This is a posture earlier work arrived at the hard way: a confident
wrong number is worse than an honest refusal.
"""
from __future__ import annotations

import numpy as np

from .config import Config
from .exemplars import ExemplarSet
from . import features as F


class Detection:
    __slots__ = ("bbox", "cls", "conf", "d1", "d2", "source", "region", "area")

    def __init__(self, bbox, cls, conf, d1, d2, source, region=None):
        self.bbox = bbox
        self.area = int(np.count_nonzero(region)) if region is not None else 0
        self.cls = cls
        self.conf = conf
        self.d1 = d1
        self.d2 = d2
        self.source = source
        self.region = region

    def as_dict(self) -> dict:
        return {"bbox": [int(v) for v in self.bbox], "cls": self.cls,
                "conf": round(float(self.conf), 4),
                "d_best": round(float(self.d1), 4),
                "d_runner_up": round(float(self.d2), 4),
                "source": self.source}


def classify(desc: dict, es: ExemplarSet, cfg: Config) -> tuple[str, float, float, float]:
    """Return (class, confidence, best distance, runner-up distance)."""
    per: dict[str, float] = {}
    for cls in es.classes:
        ds = sorted(F.distance(desc, e, cfg) for e in es.descs[cls])
        k = max(1, min(cfg.classify.k, len(ds)))
        per[cls] = float(np.mean(ds[:k]))
    order = sorted(per.items(), key=lambda kv: kv[1])
    (c1, d1) = order[0]
    d2 = order[1][1] if len(order) > 1 else d1 + 1.0

    if d1 > cfg.classify.max_dist:
        return "unknown", 0.0, d1, d2
    margin = (d2 - d1) / (d2 + d1 + 1e-6)
    if margin < cfg.classify.min_margin:
        return "unknown", 0.0, d1, d2

    # confidence falls with absolute distance and rises with the margin, so a
    # region that is both far from every exemplar *and* ambiguous cannot score
    # highly by being slightly nearer one class than the other
    conf = float(np.exp(-d1 / max(cfg.classify.conf_scale, 1e-6)) * min(1.0, margin / 0.35))
    return c1, max(0.0, min(conf, 1.0)), d1, d2


def _iou(a, b) -> float:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / max(ua, 1e-6)


def _ioa(a, b) -> float:
    """Intersection over the area of ``a``: how much of a sits inside b."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    return (iw * ih) / max((ax1 - ax0) * (ay1 - ay0), 1e-6)


def _mask_overlap(a: Detection, b: Detection) -> tuple[float, float]:
    """(IoU, containment of a in b) computed on the silhouettes, not the boxes.

    Only the overlapping rectangle is touched. Comparing the two full-frame
    masks is correct but absurdly wasteful - it made suppression cost more than
    the classifier (138 ms for a few dozen boxes at 640 px), because every pair
    walked the whole image twice. If the boxes miss, the masks cannot overlap
    and there is nothing to count.
    """
    if a.region is None or b.region is None:
        return _iou(a.bbox, b.bbox), _ioa(a.bbox, b.bbox)
    ax0, ay0, ax1, ay1 = a.bbox
    bx0, by0, bx1, by1 = b.bbox
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0, 0.0
    aa = float(a.area)
    bb = float(b.area)
    if aa <= 0 or bb <= 0:
        return 0.0, 0.0
    inter = float(np.count_nonzero(a.region[iy0:iy1, ix0:ix1]
                                   & b.region[iy0:iy1, ix0:ix1]))
    return inter / max(aa + bb - inter, 1e-6), inter / aa


def nms(dets: list[Detection], iou_thr: float, containment: float = 0.70) -> list[Detection]:
    """Greedy suppression, class-agnostic, on IoU *and* containment.

    Class-agnostic on purpose: the proposal sources often return the same fruit
    with different labels, and keeping both would count one physical object
    twice, once per class.

    Plain IoU is not enough here. The segmentation branch emits fragments - a
    sliver of one orange cut off by a watershed line - and a fragment has a low
    IoU with the whole fruit precisely because it is small, so IoU alone keeps
    both and the fruit is counted twice. Suppressing anything that lies mostly
    inside an already-kept box removes the fragment without touching two
    genuinely adjacent fruits, which overlap at their edges but never nest.
    """
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda x: (-x.conf, -(x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))):
        drop = False
        for k in keep:
            # Box overlap is a poor proxy for 'same fruit' when fruit touches:
            # two neighbouring apples share a lot of bounding box and almost no
            # silhouette. Suppressing on the masks separates those two cases.
            miou, mioa = _mask_overlap(d, k)
            if miou >= iou_thr or mioa >= containment:
                drop = True
                break
        if not drop:
            keep.append(d)
    return keep
