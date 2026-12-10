"""Hand-engineered region descriptors.

The question the brief asks is 'which features actually separate a red apple
from an orange'. Hue is the obvious answer and it is not sufficient: a red
apple and an orange sit a few degrees apart on the hue circle, a yellow-green
apple lands nearer a lime than an apple, and warm light rotates everything at
once. So hue is one block among four, and the weights are config.

No learned backbone, no embedding, no pretrained anything: every number below
is a fixed arithmetic function of the pixels.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config


# --------------------------------------------------------------------------
def _lbp_codes(gray: np.ndarray, radius: int) -> np.ndarray:
    """Rotation-invariant uniform local binary patterns, P=8.

    Orange peel is pitted and scatters light; apple skin is smooth with
    lenticels. That difference survives the illuminant changes that wreck
    hue, because LBP compares each pixel only with its own neighbours.
    """
    h, w = gray.shape
    g = gray.astype(np.int16)
    code = np.zeros((h, w), np.uint16)
    for i in range(8):
        a = 2.0 * np.pi * i / 8.0
        dx, dy = int(round(radius * np.cos(a))), int(round(-radius * np.sin(a)))
        shifted = np.roll(np.roll(g, dy, axis=0), dx, axis=1)
        code |= ((shifted >= g).astype(np.uint16) << i)
    # map each 8-bit code to a rotation-invariant uniform bin 0..9
    lut = np.zeros(256, np.uint8)
    for c in range(256):
        bits = [(c >> i) & 1 for i in range(8)]
        trans = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        lut[c] = sum(bits) if trans <= 2 else 9
    return lut[code.astype(np.uint8)]


def _radial_profile_var(region: np.ndarray) -> float:
    """How far the silhouette departs from a circle, scale-free.

    An orange is close to a disc. An apple is not: it has a stem well and a
    calyx, and it is usually taller than it is wide. This is shape evidence
    that does not depend on knowing how big the fruit should be - the mistake
    earlier work warned about when splitting touching objects.
    """
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea).reshape(-1, 2).astype(np.float32)
    if len(c) < 8:
        return 0.0
    cx, cy = c.mean(axis=0)
    r = np.sqrt((c[:, 0] - cx) ** 2 + (c[:, 1] - cy) ** 2)
    m = r.mean()
    return float(r.std() / (m + 1e-6))


# --------------------------------------------------------------------------
def context(bgr: np.ndarray, gray: np.ndarray, cfg: Config) -> dict:
    """Per-image tables computed once and reused by every candidate.

    LBP codes and the HSV conversion depend only on the image, not on the
    region. Recomputing them inside the per-candidate loop made description
    cost scale with the number of candidates for no reason at all.
    """
    ctx: dict = {}
    if cfg.feat.use_hue_hist:
        ctx["hsv"] = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    if cfg.feat.use_lbp:
        ctx["lbp"] = _lbp_codes(gray, cfg.feat.lbp_radius)
    return ctx


def describe(bgr: np.ndarray, lab: np.ndarray, gray: np.ndarray,
             region: np.ndarray, valid: np.ndarray, cfg: Config,
             ctx: dict | None = None) -> dict | None:
    """Descriptor blocks for one candidate region.

    ``region`` is the object's silhouette; ``valid`` marks pixels whose colour
    can be trusted. Colour statistics use ``region & valid`` so a blown-out
    specular highlight contributes nothing to the colour verdict, while shape
    statistics use the whole silhouette so the highlight does not eat a hole
    out of the object.
    """
    col = (region > 0) & (valid > 0)
    n_col = int(col.sum())
    n_reg = int((region > 0).sum())
    if n_reg == 0:
        return None
    if n_col < cfg.mask.min_valid_frac * n_reg or n_col < 25:
        return None

    out: dict[str, np.ndarray] = {}

    if cfg.feat.use_lab:
        L = lab[..., 0][col].astype(np.float32)
        A = lab[..., 1][col].astype(np.float32) - 128.0
        B = lab[..., 2][col].astype(np.float32) - 128.0
        out["lab"] = np.array([
            A.mean() / 64.0, B.mean() / 64.0,
            A.std() / 32.0, B.std() / 32.0,
            L.mean() / 255.0,
        ], np.float32)

    ctx = ctx if ctx is not None else context(bgr, gray, cfg)

    if cfg.feat.use_hue_hist:
        hsv = ctx["hsv"]
        hh = hsv[..., 0][col].astype(np.float32) * 2.0      # OpenCV packs hue into 0..179
        ss = hsv[..., 1][col].astype(np.float32) / 255.0
        nb = cfg.feat.hue_bins
        idx = np.clip((hh / 360.0 * nb).astype(np.int32), 0, nb - 1)
        # weighting by saturation keeps washed-out pixels from voting loudly
        hist = np.bincount(idx, weights=ss, minlength=nb).astype(np.float32)
        out["hue"] = hist / (hist.sum() + 1e-6)

    if cfg.feat.use_lbp:
        codes = ctx["lbp"]
        hist = np.bincount(codes[region > 0], minlength=10).astype(np.float32)
        out["lbp"] = hist / (hist.sum() + 1e-6)

    if cfg.feat.use_shape:
        ys, xs = np.nonzero(region)
        x0, x1 = xs.min(), xs.max() + 1
        y0, y1 = ys.min(), ys.max() + 1
        bw, bh = float(x1 - x0), float(y1 - y0)
        area = float(n_reg)
        extent = area / max(bw * bh, 1.0)
        cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solidity, ecc = 0.0, 0.0
        if cnts:
            c = max(cnts, key=cv2.contourArea)
            hull = cv2.convexHull(c)
            ha = cv2.contourArea(hull)
            solidity = area / max(ha, 1.0)
            if len(c) >= 5:
                (_, _), (ma, MA), _ = cv2.fitEllipse(c)
                ecc = float(min(ma, MA) / max(max(ma, MA), 1e-6))
        out["shape"] = np.array([
            extent, min(solidity, 1.5), ecc,
            _radial_profile_var(region),
            min(bw / max(bh, 1e-6), 3.0) / 3.0,
        ], np.float32)

    return out


# --------------------------------------------------------------------------
def _chi2(a: np.ndarray, b: np.ndarray) -> float:
    return float(0.5 * np.sum((a - b) ** 2 / (a + b + 1e-9)))


def distance(f: dict, g: dict, cfg: Config) -> float:
    """Weighted distance between two descriptors.

    Histogram blocks use chi-squared (the right metric for a histogram);
    scalar blocks use a scaled L2. Block distances are kept on roughly the
    same 0..1 scale so the configured weights mean what they look like.
    """
    tot, wsum = 0.0, 0.0
    for key, w in (("lab", cfg.feat.w_lab), ("hue", cfg.feat.w_hue),
                   ("lbp", cfg.feat.w_lbp), ("shape", cfg.feat.w_shape)):
        if w <= 0 or key not in f or key not in g:
            continue
        if key in ("hue", "lbp"):
            d = _chi2(f[key], g[key])
        else:
            d = float(np.linalg.norm(f[key] - g[key])) / np.sqrt(len(f[key]))
        tot += w * min(d, 1.5)
        wsum += w
    return tot / max(wsum, 1e-6)
