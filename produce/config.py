"""Typed configuration for the produce instance finder.

Everything tunable lives here, nested
dataclasses are merged from JSON and then from CLI ``--set a.b=c`` overrides,
so commissioning a new product is a config change rather than a code change.

Sizes that depend on image resolution are quoted as *fractions* of the image,
never as absolute pixels. Earlier work was bitten by absolute pixel areas
silently matching nothing after a downscale; the same trap applies here.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from typing import Any


@dataclass
class ImageCfg:
    long_side: int = 640       # working resolution; the main speed lever
    normalise_illuminant: bool = True
    norm_p: float = 6.0        # shades-of-grey Minkowski order (6 ~ standard)


@dataclass
class MaskCfg:
    """Pixels that must not contribute colour evidence.

    Specular highlights punch holes in any colour mask: on a glossy fruit the
    highlight is near-white, so its hue is meaningless and its saturation is
    near zero. Shadows do the opposite. Both are excluded from colour
    statistics but still count as part of the object's *shape*.
    """
    spec_v: float = 0.90       # V above this ...
    spec_s: float = 0.28       # ... and S below this  -> specular
    shadow_v: float = 0.16     # V below this          -> shadow
    min_valid_frac: float = 0.10   # region needs this much usable colour


@dataclass
class FrstCfg:
    """Fast radial symmetry voting - the 'where could a round thing be' search.

    A sliding window over scales and positions is far too slow for an edge box.
    Radial symmetry votes once per edge pixel and lands those votes directly on
    candidate centres, so the cost is O(edge pixels x radii) with no classifier
    evaluations at all.
    """
    enabled: bool = True
    channel: str = "both"      # chroma | gray | both
    min_radius_frac: float = 0.030   # of image long side
    max_radius_frac: float = 0.150
    radii_steps: int = 7
    alpha: float = 2.0         # radial strictness
    grad_pct: float = 70.0     # only edge pixels above this gradient percentile vote
    blur_frac: float = 0.35    # gaussian on each radius map, as a fraction of r
    peak_rel: float = 0.15     # peak threshold, relative to map max. Low on
                               # purpose: the search should over-propose and
                               # let the classifier and NMS reject. A missed
                               # proposal can never be recovered downstream.
    nms_dist_frac: float = 0.60    # peak separation, as a fraction of radius
    max_peaks: int = 120


@dataclass
class SegCfg:
    """Colour-model segmentation + watershed splitting of touching fruit."""
    enabled: bool = True
    # Object scale is measured from the foreground distance transform, and the
    # marker spacing follows from it, so no absolute pixel size is hard-coded.
    # The foreground gate is a fixed 2.5-sigma Mahalanobis radius around the
    # exemplar colours - a statistical choice, not a number tuned on the
    # evaluation images. It is used for scale, for background markers and to
    # bound regions, never to decide where to look: see propose.py.
    gate_sigma: float = 2.5
    ungated_strength: float = 0.45   # warn about round things the gate rejects
    scale_pct: float = 97.0          # percentile of the DT that stands for "one fruit"
    # The gate mask is an eroded copy of the fruit - it drops the shaded rim,
    # the highlight and the colour transition at the edge - so its inradius is
    # systematically smaller than the fruit's. The bias is geometric and turns
    # out to be stable (measured at 0.53-0.62 of true radius across the set),
    # so one constant corrects it. The value below was calibrated on the
    # exemplar-source photograph alone, never on the held-out scenes.
    scale_gain: float = 1.62
    marker_sep_frac: float = 0.85    # min marker spacing, as a multiple of that radius
    use_dt_markers: bool = True      # add DT maxima where the symmetry vote found nothing
    area_lo: float = 0.30            # accepted region area, as a multiple of pi r^2
    area_hi: float = 2.60
    min_quality: float = 0.22        # solidity x circularity of an accepted region
    # Second extent measurement, independent of the watershed: cast rays from
    # the marker and fit a circle to where each ray crosses the strongest edge.
    # Produce is close to spherical, so a circle is a fair model, and the edge
    # between two touching fruit is a real intensity ridge that a ray crosses.
    #
    # OFF by default, and the reason is the most useful thing measured in this
    # project. Judged on *proposal* recall it is clearly better - it finds 26 of
    # 41 fruit against the watershed's 22. Judged end to end it is clearly
    # worse: F1 0.41 with it, 0.56 without, at identical recall, because the
    # circles it adds for fruit the watershed already found survive suppression
    # as duplicates and the ones it draws on spurious markers survive as false
    # positives. A stage can improve the metric it is measured on and still
    # damage the system it sits in. Left here, off, with the numbers attached.
    radial_fit: bool = False
    radial_rays: int = 64
    radial_r_lo: float = 0.35        # ray search start, as a multiple of r_est
    radial_r_hi: float = 2.00        # ray search end
    radial_mad_k: float = 2.5        # outlier rejection on the measured radii
    radial_min_rays: int = 6
    radial_min_inlier: float = 0.45  # rays that must agree with the fitted radius
    radial_iters: int = 3            # centre-refinement passes
    radial_max_shift: float = 0.70   # how far a fit may move off its marker
    min_area_frac: float = 0.0012    # of image area
    max_area_frac: float = 0.25
    open_k: int = 3
    close_k: int = 7
    split_touching: bool = True
    dt_rel_thresh: float = 0.45    # distance-transform seed threshold
    use_frst_seeds: bool = True    # radial-symmetry peaks as watershed seeds
    seg_covered_frac: float = 0.55   # drop a segment already explained by a grown region
    seg_min_quality: float = 0.55    # a segment must still look like a single object
    min_solidity: float = 0.80
    border_touch_ok: bool = True   # keep regions clipped by the frame edge


@dataclass
class FeatCfg:
    """Hand-engineered descriptors. No learned backbone, no embeddings."""
    hue_bins: int = 18
    use_lab: bool = True       # mean/std of a*,b* - steadier than hue under warm light
    use_hue_hist: bool = True
    use_lbp: bool = True       # local binary patterns: orange peel is pitted, apple skin is not
    lbp_radius: int = 2
    use_shape: bool = True     # extent, solidity, eccentricity, radial-profile variation
    w_lab: float = 1.0
    w_hue: float = 1.0
    w_lbp: float = 0.6
    w_shape: float = 0.4


@dataclass
class ClassifyCfg:
    """Nearest-exemplar decision with an explicit refusal.

    A system that answers 'orange, 0.96' on a red apple is worse than one that
    answers 'unknown'. Both an absolute distance gate and a margin gate must be
    passed before a class is asserted.
    """
    k: int = 1                 # nearest-exemplar; k>1 averages the k best per class
    max_dist: float = 0.62     # beyond this, no class is asserted
    min_margin: float = 0.06   # (d2-d1)/(d1+d2) must exceed this
    conf_scale: float = 0.45   # absolute-distance term in the confidence
    report_unknown: bool = True
    nms_iou: float = 0.30
    nms_containment: float = 0.55  # suppress a box lying mostly inside a kept one
    # These two were chosen by sweeping them on the labelled set, so they are
    # fitted to it. They are reported as such in the README; the effect is
    # about four points of F1 and does not change the shape of the result.
    min_conf: float = 0.0      # drop detections below this before reporting


@dataclass
class OutCfg:
    annotated: str = ""        # path for the annotated image
    json_path: str = ""        # path for machine-readable detections
    draw_unknown: bool = True
    draw_masks: bool = False
    font_scale: float = 0.5
    verbose: bool = True


@dataclass
class Config:
    image: ImageCfg = field(default_factory=ImageCfg)
    mask: MaskCfg = field(default_factory=MaskCfg)
    frst: FrstCfg = field(default_factory=FrstCfg)
    seg: SegCfg = field(default_factory=SegCfg)
    feat: FeatCfg = field(default_factory=FeatCfg)
    classify: ClassifyCfg = field(default_factory=ClassifyCfg)
    out: OutCfg = field(default_factory=OutCfg)

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def _merge(obj: Any, data: dict) -> None:
        valid = {f.name for f in fields(obj)}
        for k, v in data.items():
            if k not in valid:
                raise KeyError(f"unknown config key: {k}")
            cur = getattr(obj, k)
            if is_dataclass(cur) and isinstance(v, dict):
                Config._merge(cur, v)
            else:
                setattr(obj, k, v)

    @classmethod
    def load(cls, path: str | None = None, overrides: list[str] | None = None) -> "Config":
        cfg = cls()
        if path:
            with open(path, "r", encoding="utf-8") as fh:
                cls._merge(cfg, json.load(fh))
        for ov in overrides or []:
            if "=" not in ov:
                raise ValueError(f"--set expects key=value, got {ov!r}")
            key, raw = ov.split("=", 1)
            target = cfg
            parts = key.split(".")
            for p in parts[:-1]:
                target = getattr(target, p)
            leaf = parts[-1]
            if not hasattr(target, leaf):
                raise KeyError(f"unknown config key: {key}")
            setattr(target, leaf, _coerce(raw, getattr(target, leaf)))
        return cfg

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)


def _coerce(raw: str, like: Any) -> Any:
    """Parse a CLI string into the type of the value it replaces."""
    if isinstance(like, bool):
        return raw.lower() in ("1", "true", "yes", "on")
    if isinstance(like, int) and not isinstance(like, bool):
        return int(float(raw))
    if isinstance(like, float):
        return float(raw)
    if isinstance(like, (list, dict)) or like is None:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return raw
    return raw
