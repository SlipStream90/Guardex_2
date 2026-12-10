"""Colour handling, highlight/shadow masks, and the radial-symmetry search.

Nothing here learns anything. Every operation is a fixed transform or a vote.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config


# --------------------------------------------------------------------------
# colour
# --------------------------------------------------------------------------
def shades_of_grey(bgr: np.ndarray, p: float = 6.0) -> np.ndarray:
    """Minkowski-norm illuminant normalisation.

    Grey-world (p=1) is famously wrong when one colour dominates the frame -
    a crate of oranges *is* mostly orange, and grey-world would helpfully
    neutralise exactly the signal we need. Higher p leans on the brightest
    pixels instead, which is closer to a specular estimate of the illuminant
    and much safer on single-product scenes.
    """
    f = bgr.astype(np.float32) + 1e-6
    norm = np.power(np.power(f, p).mean(axis=(0, 1)), 1.0 / p)
    gain = norm.mean() / norm
    return np.clip(f * gain, 0, 255).astype(np.uint8)


def valid_colour_mask(bgr: np.ndarray, cfg: Config) -> np.ndarray:
    """Pixels whose colour can be trusted: not a specular highlight, not a shadow.

    This is the direct answer to 'specular highlights punch holes in colour
    masks'. Rather than trying to repair the hole, we mark those pixels as
    carrying no colour evidence, and let shape fill the gap.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[..., 1].astype(np.float32) / 255.0
    v = hsv[..., 2].astype(np.float32) / 255.0
    spec = (v >= cfg.mask.spec_v) & (s <= cfg.mask.spec_s)
    shade = v <= cfg.mask.shadow_v
    return (~(spec | shade)).astype(np.uint8)


def chroma_map(bgr: np.ndarray) -> np.ndarray:
    """Distance from neutral grey in CIELAB a*b*, as uint8.

    Used as the voting channel for radial symmetry. Luminance is a poor
    channel here: fruit is brighter than the gaps between it but *darker*
    than a white bowl, so a luminance vote flips polarity within one image.
    Chroma does not - produce is chromatic, bowls, crates and tabletops much
    less so - which makes the vote polarity stable across the whole frame.
    """
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0
    c = np.sqrt(a * a + b * b)
    c = c / (c.max() + 1e-6) * 255.0
    return c.astype(np.uint8)


# --------------------------------------------------------------------------
# fast radial symmetry transform  (Loy & Zelinsky 2003)
# --------------------------------------------------------------------------
def frst(img: np.ndarray, radii: list[int], alpha: float, grad_pct: float,
         blur_frac: float) -> np.ndarray:
    """Vote for centres of roughly circular bright regions.

    One pass per radius. Each sufficiently strong edge pixel throws a single
    vote at the point one radius along its gradient; round objects collect a
    sharp pile of votes at their centre and nothing else does. The cost does
    not depend on how many objects are present, which is what makes it an
    affordable search on an edge device.
    """
    g = img.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    if mag.max() <= 0:
        return np.zeros_like(g)
    thr = np.percentile(mag, grad_pct)
    ys, xs = np.nonzero(mag > max(thr, 1e-6))
    if ys.size == 0:
        return np.zeros_like(g)
    m = mag[ys, xs]
    ux = gx[ys, xs] / (m + 1e-6)
    uy = gy[ys, xs] / (m + 1e-6)
    H, W = g.shape
    maps = np.zeros((len(radii), H, W), np.float32)

    for ri, n in enumerate(radii):
        px = np.rint(xs + ux * n).astype(np.int32)
        py = np.rint(ys + uy * n).astype(np.int32)
        # Votes that land outside the frame are dropped, not clamped. Clamping
        # piles every outward-pointing edge onto the border and manufactures a
        # bright false centre along each image edge.
        ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
        if not ok.any():
            continue
        idx = py[ok] * W + px[ok]
        O = np.bincount(idx, minlength=H * W).astype(np.float32).reshape(H, W)
        M = np.bincount(idx, weights=m[ok], minlength=H * W).astype(np.float32).reshape(H, W)
        # Loy & Zelinsky's radial strictness normaliser: a fixed constant per
        # radius, with the orientation count saturating at it. Normalising by
        # the observed maximum instead makes each radius self-scaling, so a
        # map containing nothing but noise is stretched to look confident.
        kn = 8.0 if n == 1 else 9.9
        O = np.minimum(O, kn)
        F = np.power(O / kn, alpha) * (M / kn)
        sig = max(blur_frac * n, 0.8)
        k = int(2 * round(1.5 * sig) + 1)
        maps[ri] = cv2.GaussianBlur(F, (k, k), sig)
    # Keep the per-radius stack: the radius that wins at a peak is the object's
    # size estimate. Averaging the stack throws that away and leaves every
    # candidate the same guessed radius.
    return maps


def frst_peaks(maps: np.ndarray, cfg: Config, radii: list[int]) -> list[tuple[int, int, float, float]]:
    """Local maxima of the symmetry stack -> candidate (x, y, radius, strength)."""
    if maps.size == 0 or maps.max() <= 0:
        return []
    sym = maps.max(axis=0)
    best_r = maps.argmax(axis=0)
    r_typ = 0.5 * (radii[0] + radii[-1])
    sep = max(int(cfg.frst.nms_dist_frac * r_typ), 2)
    k = 2 * sep + 1
    mx = cv2.dilate(sym, np.ones((k, k), np.uint8))
    thr = cfg.frst.peak_rel * float(sym.max())
    guard = np.zeros_like(sym, bool)
    b = max(int(0.02 * max(sym.shape)), 2)
    guard[b:-b, b:-b] = True
    ys, xs = np.nonzero((sym >= mx - 1e-9) & (sym > thr) & guard)
    if ys.size == 0:
        return []
    vals = sym[ys, xs]
    order = np.argsort(-vals)[: cfg.frst.max_peaks]
    out = []
    for i in order:
        y, x = int(ys[i]), int(xs[i])
        out.append((x, y, float(radii[int(best_r[y, x])]), float(vals[i] / sym.max())))
    return out


def radii_for(cfg: Config, long_side: int) -> list[int]:
    lo = max(int(cfg.frst.min_radius_frac * long_side), 3)
    hi = max(int(cfg.frst.max_radius_frac * long_side), lo + 1)
    n = max(cfg.frst.radii_steps, 1)
    return sorted({int(round(r)) for r in np.linspace(lo, hi, n)})
