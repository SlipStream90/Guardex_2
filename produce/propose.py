"""Where could an object be? - the search stage.

A sliding window over positions and scales would evaluate tens of thousands of
descriptors per image; on an ARM edge box that is seconds, not milliseconds.
Everything here is near-linear in image size and yields tens of candidates.

**The search must not share the classifier's assumptions.** An earlier version
proposed regions by gating on the exemplar colour model - the same model that
later decides the class. It found oranges beautifully and was blind to every
pale apple in the bowl, and because the proposer and the classifier agreed,
nothing in the system noticed. That is an earlier project's mistake repeated:
two stages sharing one wrong assumption confirm each other. Nothing below looks
at the exemplars.

The stages are:

1. **chromatic foreground** - Otsu on distance-from-grey. Produce is coloured;
   bowls, crates, cloth and worktops are much less so. No hue window, so it
   does not care whether the product is red, green or orange.
2. **object scale**, read from the distance transform of that foreground. The
   radial-symmetry vote cannot supply this: its per-radius maps are blurred in
   proportion to their own radius, which costs the large radii peak amplitude
   and biases the arg-max hard towards the smallest radius in the set. The
   distance transform has no such bias.
3. **markers** - radial-symmetry peaks, thinned to one per object using that
   scale, plus distance-transform maxima for fruit the symmetry vote missed.
4. **marker-controlled watershed** on the colour image. This is what separates
   touching fruit: two green apples pressed together are one blob to any
   colour rule, but the watershed cuts them along the real intensity ridge
   between them. The cut comes from a visible edge, never from a size prior.
"""
from __future__ import annotations

import cv2
import numpy as np

from .config import Config
from . import imaging as I


class Candidate:
    __slots__ = ("region", "bbox", "source", "score")

    def __init__(self, region: np.ndarray, source: str, score: float = 0.0):
        self.region = region
        ys, xs = np.nonzero(region)
        self.bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        self.source = source
        self.score = score


def _roundness(region: np.ndarray) -> float:
    """solidity x circularity: ~1.0 for a clean disc, low for a leaked blob."""
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    a = cv2.contourArea(c)
    per = cv2.arcLength(c, True)
    if a <= 0 or per <= 0:
        return 0.0
    circ = 4.0 * np.pi * a / (per * per)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float(min(circ, 1.0) * min(a / max(hull, 1e-6), 1.0))


def _fill_holes(m: np.ndarray) -> np.ndarray:
    """Fill interior holes, leaving the outline alone."""
    h, w = m.shape
    ff = m.copy()
    pad = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, pad, (0, 0), 1)
    return (m | (1 - ff)).astype(np.uint8)


def chromatic_mask(bgr: np.ndarray, valid: np.ndarray, cfg: Config) -> np.ndarray:
    """Chromatic foreground, with no reference to the exemplars."""
    ch = I.chroma_map(bgr)
    _t, m = cv2.threshold(ch, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = m.astype(np.uint8)
    # Specular highlights are colourless and would punch a hole straight
    # through a glossy fruit, so they are added back to the foreground; only
    # deep shadow is removed.
    spec = ((valid == 0) & (cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2] >
                            int(cfg.mask.spec_v * 255))).astype(np.uint8)
    m = np.maximum(m, spec)
    if cfg.seg.open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.seg.open_k,) * 2))
    if cfg.seg.close_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.seg.close_k,) * 2))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    return m


def object_scale(fg: np.ndarray, cfg: Config) -> float:
    """Typical object radius, in pixels, from the foreground distance transform.

    Even when several fruit merge into one blob, that blob is a chain of discs,
    so the distance transform still peaks at roughly one fruit radius rather
    than at the size of the whole chain.
    """
    dt = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    v = dt[fg > 0]
    if v.size < 50:
        return 0.0
    return float(np.percentile(v, cfg.seg.scale_pct))


def _peaks(bgr: np.ndarray, cfg: Config, sep: float) -> list[tuple[int, int, float, float]]:
    H, W = bgr.shape[:2]
    radii = I.radii_for(cfg, max(H, W))
    chans = []
    if cfg.frst.channel in ("chroma", "both"):
        chans.append(I.chroma_map(bgr))
    if cfg.frst.channel in ("gray", "both"):
        chans.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    out: list[tuple[int, int, float, float]] = []
    for ch in chans:
        maps = I.frst(ch, radii, cfg.frst.alpha, cfg.frst.grad_pct, cfg.frst.blur_frac)
        out.extend(I.frst_peaks(maps, cfg, radii))
    merged: list[tuple[int, int, float, float]] = []
    s2 = sep * sep
    for p in sorted(out, key=lambda q: -q[3]):
        if all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > s2 for q in merged):
            merged.append(p)
    return merged[: cfg.frst.max_peaks]


def _dt_markers(fg: np.ndarray, taken: list, sep: float) -> list[tuple[int, int]]:
    """Distance-transform maxima, for objects the symmetry vote did not find.

    A fruit that is half shadowed, or cut by the frame edge, often has too
    little of its outline visible to collect a symmetry vote, but it still
    owns a local maximum of the distance transform.
    """
    dt = cv2.distanceTransform(fg, cv2.DIST_L2, 5)
    k = max(int(sep), 3)
    k = k + 1 - k % 2
    mx = cv2.dilate(dt, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((dt >= mx - 1e-6) & (dt > 0.45 * sep))
    out: list[tuple[int, int]] = []
    s2 = sep * sep
    for x, y in zip(xs.tolist(), ys.tolist()):
        if all((x - p[0]) ** 2 + (y - p[1]) ** 2 > s2 for p in taken + out):
            out.append((x, y))
    return out


def gate_mask(lab: np.ndarray, es, cfg: Config, valid: np.ndarray) -> np.ndarray:
    """Foreground: pixels within 2.5 sigma of an exemplar colour.

    This is the one place the exemplars touch the search, and it is deliberately
    limited to *bounding* regions and estimating scale - never to deciding where
    to look. A purely chromatic Otsu foreground was tried first and failed for a
    mundane reason: a wooden bowl is as chromatic as an orange, so the bowl
    joined the foreground, the distance-transform scale estimate doubled, and
    several fruit ended up sharing one marker.

    The risk of gating on the exemplars is the one that bit the first version of
    this file - produce the bank has never seen becomes invisible. That is why
    ``keep_ungated_peaks`` exists: a round object the gate rejects is still
    proposed, still described and still reported, usually as ``unknown``. The
    system can be wrong about what something is; it should not be unable to see
    that something is there.
    """
    d = es.colour_distance(lab)
    m = ((d < cfg.seg.gate_sigma) & (valid > 0)).astype(np.uint8)
    if cfg.seg.open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.seg.open_k,) * 2))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(cfg.seg.close_k, 9),) * 2))
    return m


def radial_extent(grad: np.ndarray, cx: float, cy: float, r_est: float,
                  cfg: Config) -> tuple[float, float, float] | None:
    """Measure centre and radius by finding the object's edge along rays.

    The watershed measures extent by flooding; this measures it by looking for
    the boundary directly, and the two fail on different fruit. Where a fruit
    shares a colour with the bowl behind it the flood runs on and the watershed
    region is wrong, but a ray still crosses a real intensity edge at the rim.
    Where a fruit is partly occluded the ray hits the occluder instead, but the
    flood is still right.

    The centre is refined, not taken on trust. The symmetry peak is only
    approximately central, and a disc is unforgiving about that: a centre out
    by a third of a radius drags the overlap with the true fruit below a half
    however good the radius is. Measured over the whole evaluation set, badly
    centred or badly sized circles were the single largest source of false
    positives, so each fit re-centres on the boundary points it found and
    measures again.

    Radius and centre are *medians* over rays with MAD outlier rejection, so
    the few rays that run into a neighbouring fruit, a stem or a highlight
    cannot move the answer.
    """
    H, W = grad.shape
    n = cfg.seg.radial_rays
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ct, st = np.cos(th), np.sin(th)
    R = None
    inlier = 0.0
    for _ in range(max(cfg.seg.radial_iters, 1)):
        rs = np.arange(max(cfg.seg.radial_r_lo * r_est, 4.0),
                       cfg.seg.radial_r_hi * r_est, 1.0)
        if rs.size < 4:
            return None
        xs = cx + np.outer(ct, rs)
        ys = cy + np.outer(st, rs)
        ok = (xs >= 0) & (xs < W - 1) & (ys >= 0) & (ys < H - 1)
        g = grad[np.clip(ys, 0, H - 1).astype(np.int32),
                 np.clip(xs, 0, W - 1).astype(np.int32)] * ok
        idx = np.argmax(g, axis=1)
        rad = rs[idx]
        strength = g[np.arange(n), idx]
        good = strength > np.percentile(strength, 25)
        if good.sum() < cfg.seg.radial_min_rays:
            return None
        rr = rad[good]
        med = float(np.median(rr))
        mad = float(np.median(np.abs(rr - med))) + 1e-6
        keep = np.abs(rr - med) < cfg.seg.radial_mad_k * mad
        if keep.sum() < cfg.seg.radial_min_rays:
            return None
        R = float(np.median(rr[keep]))
        tol = max(cfg.seg.radial_mad_k * mad, 0.12 * R)
        inl = np.abs(rad - R) < tol
        inlier = float(np.mean(inl))
        if inl.sum() < cfg.seg.radial_min_rays:
            return None
        # re-centre on the midpoint of the inlier boundary points
        bx = cx + ct[inl] * rad[inl]
        by = cy + st[inl] * rad[inl]
        ncx, ncy = float(np.median(bx)), float(np.median(by))
        if abs(ncx - cx) < 0.5 and abs(ncy - cy) < 0.5:
            cx, cy = ncx, ncy
            break
        cx, cy = ncx, ncy
    if R is None:
        return None
    return cx, cy, R, inlier


def proposals(bgr: np.ndarray, lab: np.ndarray, cfg: Config,
              valid: np.ndarray, es=None) -> tuple[list[Candidate], dict]:
    H, W = bgr.shape[:2]
    dbg: dict = {}

    # Two foregrounds, each used for what it is actually good at.
    #
    # The *bound* is the chromatic Otsu mask: inclusive, exemplar-free, and it
    # keeps pale and unfamiliar produce inside the search. Its weakness is that
    # a wooden bowl or a wicker crate is every bit as chromatic as an orange,
    # so it swallows the container too.
    #
    # The *scale* is measured on the tight exemplar gate instead, because that
    # weakness matters here and nowhere else: with the bowl in the foreground
    # the distance transform peaks on the bowl, the estimated fruit radius came
    # out at roughly twice the truth, the markers were spaced twice too far
    # apart and several fruit shared one marker. Scale is a single scalar - a
    # far smaller thing to trust the exemplars with than the extent of every
    # region.
    fg = chromatic_mask(bgr, valid, cfg)
    gate = gate_mask(lab, es, cfg, valid) if es is not None else fg
    dbg["mask"] = fg
    dbg["gate"] = gate
    r_est = object_scale(gate, cfg) * cfg.seg.scale_gain
    if r_est < 4:
        r_est = object_scale(fg, cfg)
    dbg["r_est"] = r_est
    if r_est < 4:
        dbg["n_candidates"] = 0
        return [], dbg

    sep = max(cfg.seg.marker_sep_frac * r_est, 4.0)
    peaks_all = _peaks(bgr, cfg, sep) if cfg.frst.enabled else []
    peaks = [p for p in peaks_all
             if fg[min(max(p[1], 0), H - 1), min(max(p[0], 0), W - 1)] > 0]
    dbg["peaks"] = peaks

    centres = [(p[0], p[1]) for p in peaks]
    if cfg.seg.use_dt_markers:
        centres += _dt_markers(fg, centres, sep)
    dbg["centres"] = centres
    if not centres:
        dbg["n_candidates"] = 0
        return [], dbg

    markers = np.zeros((H, W), np.int32)
    bg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=2)
    markers[bg == 0] = 1
    mr = max(int(0.12 * r_est), 3)
    for i, (x, y) in enumerate(centres):
        cv2.circle(markers, (x, y), mr, i + 2, -1)
    ws = cv2.watershed(cv2.GaussianBlur(bgr, (5, 5), 0), markers)

    amin = max(cfg.seg.min_area_frac * H * W, cfg.seg.area_lo * np.pi * r_est * r_est)
    amax = min(cfg.seg.max_area_frac * H * W, cfg.seg.area_hi * np.pi * r_est * r_est)
    cands: list[Candidate] = []
    for i in range(len(centres)):
        # The watershed label is taken whole, not intersected with the
        # foreground. Intersecting re-imposes every hole and ragged edge the
        # threshold left behind - above all the specular highlights, which are
        # colourless and so fall out of any chromatic mask. A highlight is part
        # of the fruit; punching it out destroys solidity and the radial
        # profile, and those are the very features the shape test relies on.
        m = (ws == i + 2).astype(np.uint8)
        m = _fill_holes(m)
        a = int(m.sum())
        if a < amin or a > amax:
            continue
        n, lbl, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:                       # keep only the lobe holding the marker
            big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            m = (lbl == big).astype(np.uint8)
            a = int(m.sum())
            if a < amin:
                continue
        q = _roundness(m)
        if q < cfg.seg.min_quality:
            continue
        cands.append(Candidate(m, "ws", q))

    if cfg.seg.radial_fit:
        sm = cv2.GaussianBlur(lab.astype(np.float32), (5, 5), 0)
        gx = cv2.Sobel(sm, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(sm, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt((gx * gx + gy * gy).sum(axis=2))
        for (x, y) in centres:
            fit = radial_extent(grad, float(x), float(y), r_est, cfg)
            if fit is None:
                continue
            rx, ry, R, inlier = fit
            if R < 0.30 * r_est or inlier < cfg.seg.radial_min_inlier:
                continue
            if (rx - x) ** 2 + (ry - y) ** 2 > (cfg.seg.radial_max_shift * r_est) ** 2:
                continue        # the fit walked off its marker; do not trust it
            disc = np.zeros((H, W), np.uint8)
            cv2.circle(disc, (int(round(rx)), int(round(ry))), int(round(R)), 1, -1)
            a = int(disc.sum())
            if a < amin or a > amax:
                continue
            cands.append(Candidate(disc, "radial", inlier))

    # Independent of the gate, and reported rather than asserted. Strong radial
    # symmetry outside the colour gate means a round object the exemplars do
    # not describe - which is exactly how this system would go blind to a new
    # product. Emitting a detection there was tried and was much worse than
    # useless: a disc at every ungated peak buried the real fruit in false
    # positives (precision fell to 0.03). So it is surfaced as a warning
    # instead. The operator learns the bank may be incomplete; the detector
    # does not start inventing fruit to prove the point.
    ungated = 0
    covered = np.zeros((H, W), np.uint8)
    for c in cands:
        covered |= c.region
    for x, y, _r, s_ in peaks_all:
        if 0 <= y < H and 0 <= x < W and (fg[y, x] > 0 or covered[y, x] > 0):
            continue
        if s_ >= cfg.seg.ungated_strength:
            ungated += 1
    dbg["ungated_peaks"] = ungated

    dbg["n_candidates"] = len(cands)
    return cands, dbg
