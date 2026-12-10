"""CLI: find and label every apple and orange in one photograph.

    python -m produce.app --image data/images/x.jpg \
        --exemplars config/exemplars.json \
        --out out/x_annotated.jpg
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

from .config import Config
from . import exemplars as E
from . import pipeline as PL
from . import viz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="photograph to process")
    ap.add_argument("--exemplars", required=True, help="JSON spec of exemplar patches")
    ap.add_argument("--config", default="", help="optional JSON config")
    ap.add_argument("--set", action="append", default=[], metavar="a.b=c",
                    help="override a config value, repeatable")
    ap.add_argument("--out", default="", help="annotated image path")
    ap.add_argument("--json", dest="json_path", default="", help="detections JSON path")
    ap.add_argument("--image-root", default="", help="root for exemplar image paths")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)

    cfg = Config.load(a.config or None, a.set)
    if a.out:
        cfg.out.annotated = a.out
    if a.json_path:
        cfg.out.json_path = a.json_path

    es = E.load(a.exemplars, cfg, a.image_root)
    res = PL.run(a.image, es, cfg)

    named = {k: v for k, v in res.counts.items() if k not in ("unknown", "other")}
    if not a.quiet:
        print(f"image   : {a.image}")
        print(f"working : {res.image.shape[1]}x{res.image.shape[0]} px")
        print(f"proposals: {res.debug.get('n_candidates', 0)}")
        print("counts  : " + ", ".join(f"{k}={v}" for k, v in sorted(named.items())))
        print(f"          unknown={res.counts.get('unknown', 0)}, "
              f"other={res.counts.get('other', 0)} (reported, not counted)")
        up = res.debug.get("ungated_peaks", 0)
        if up:
            print(f"warning : {up} round object(s) outside the exemplar colour gate - "
                  f"the exemplar bank may not cover everything on this line")
        print("timing  : " + ", ".join(f"{k}={v:.1f}" for k, v in res.timings.items()))

    if cfg.out.annotated:
        os.makedirs(os.path.dirname(cfg.out.annotated) or ".", exist_ok=True)
        cv2.imwrite(cfg.out.annotated, viz.draw(res.image, res.dets, cfg, res.counts))
        if not a.quiet:
            print(f"wrote   : {cfg.out.annotated}")
    if cfg.out.json_path:
        os.makedirs(os.path.dirname(cfg.out.json_path) or ".", exist_ok=True)
        with open(cfg.out.json_path, "w", encoding="utf-8") as fh:
            json.dump({"image": a.image,
                       "size": [res.image.shape[1], res.image.shape[0]],
                       "counts": res.counts,
                       "timings_ms": {k: round(v, 2) for k, v in res.timings.items()},
                       "detections": [d.as_dict() for d in res.dets]}, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
