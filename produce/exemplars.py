"""The only thing in this system that is fitted to data.

A handful of patches, cropped by the operator from a photograph, define what
the product looks like today. Two things are built from them:

* a **colour gate** - a Gaussian per class in CIELAB, used to decide which
  pixels could plausibly be produce at all;
* a **descriptor bank** - the full feature vector of each patch, used as the
  nearest-neighbour reference at decision time.

There is no training loop, no weights file and no gradient. Re-commissioning
for a new product means re-cropping four or five patches.
"""
from __future__ import annotations

import json
import os

import cv2
import numpy as np

from .config import Config
from . import features as F
from . import imaging as I


class ExemplarSet:
    """Exemplar patches, optionally including *negatives*.

    A negative class is a product that is present on the line but is not being
    counted - limes beside the apples, say. It takes part in the
    nearest-neighbour vote like any other class, so a lime is matched to a lime
    and not to the nearest apple, but a region assigned to it is reported as
    ``other`` and never counted. Without one, limes are not merely uncounted:
    they are actively asserted to be apples, because with only apple and orange
    in the bank the nearest exemplar to a lime is a green apple and the margin
    gate sees a perfectly confident decision. Cropping one negative patch is
    the operator's answer to that, and it costs nothing at run time.
    """

    def __init__(self) -> None:
        self.classes: list[str] = []
        self.negatives: set[str] = set()
        self.descs: dict[str, list[dict]] = {}
        self.mu: dict[str, np.ndarray] = {}
        self.icov: dict[str, np.ndarray] = {}
        self.patches: dict[str, list[tuple[str, tuple[int, int, int, int]]]] = {}

    # ---- colour gate ----------------------------------------------------
    def colour_distance(self, lab: np.ndarray) -> np.ndarray:
        """Per-pixel Mahalanobis distance to the nearest class colour model."""
        h, w = lab.shape[:2]
        x = lab.reshape(-1, 3).astype(np.float32)
        best = np.full(x.shape[0], np.inf, np.float32)
        for c in self.classes:
            d = x - self.mu[c]
            m = np.einsum("ij,jk,ik->i", d, self.icov[c], d)
            np.minimum(best, np.sqrt(np.maximum(m, 0.0)), out=best)
        return best.reshape(h, w)


def _shrink(box: tuple[int, int, int, int], frac: float) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * frac * 0.5, (y1 - y0) * frac * 0.5
    return (int(x0 + dx), int(y0 + dy), int(x1 - dx), int(y1 - dy))


def load(spec_path: str, cfg: Config, image_root: str = "") -> ExemplarSet:
    """Build an ExemplarSet from a JSON spec of normalised patch boxes."""
    with open(spec_path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    shrink = float(spec.get("shrink", 0.25))
    es = ExemplarSet()
    es.negatives = set(spec.get("negatives", []))
    pix: dict[str, list[np.ndarray]] = {}

    for cls, items in spec["classes"].items():
        es.classes.append(cls)
        es.descs[cls] = []
        es.patches[cls] = []
        pix[cls] = []
        for it in items:
            path = it["image"]
            if image_root and not os.path.isabs(path):
                path = os.path.join(image_root, path)
            bgr = cv2.imread(path)
            if bgr is None:
                raise FileNotFoundError(f"exemplar image not found: {path}")
            bgr = _resize(bgr, cfg.image.long_side)
            if cfg.image.normalise_illuminant:
                bgr = I.shades_of_grey(bgr, cfg.image.norm_p)
            H, W = bgr.shape[:2]
            nx0, ny0, nx1, ny1 = it["xyxy"]
            box = (int(nx0 * W), int(ny0 * H), int(nx1 * W), int(ny1 * H))
            x0, y0, x1, y1 = _shrink(box, shrink)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, W), min(y1, H)
            if x1 - x0 < 6 or y1 - y0 < 6:
                raise ValueError(f"exemplar patch too small after shrink: {it}")

            sub = bgr[y0:y1, x0:x1]
            lab = cv2.cvtColor(sub, cv2.COLOR_BGR2LAB)
            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
            valid = I.valid_colour_mask(sub, cfg)
            # an exemplar patch is an interior crop, so the whole patch is
            # the region; only highlight/shadow pixels are dropped
            region = np.ones(sub.shape[:2], np.uint8)
            d = F.describe(sub, lab, gray, region, valid, cfg)
            if d is None:
                raise ValueError(f"exemplar patch has no usable colour: {it}")
            es.descs[cls].append(d)
            es.patches[cls].append((path, (x0, y0, x1, y1)))
            pix[cls].append(lab[valid > 0].reshape(-1, 3).astype(np.float32))

    for cls in es.classes:
        X = np.concatenate(pix[cls], axis=0)
        es.mu[cls] = X.mean(axis=0)
        cov = np.cov(X.T) + np.eye(3, dtype=np.float32) * 4.0
        es.icov[cls] = np.linalg.inv(cov).astype(np.float32)
    return es


def _resize(bgr: np.ndarray, long_side: int) -> np.ndarray:
    h, w = bgr.shape[:2]
    s = long_side / max(h, w)
    if abs(s - 1.0) < 1e-3:
        return bgr
    return cv2.resize(bgr, (max(round(w * s), 1), max(round(h * s), 1)),
                      interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
