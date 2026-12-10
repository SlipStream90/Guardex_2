"""Run the finder over a directory of images, writing detections + annotations."""
from __future__ import annotations

import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
from produce.config import Config
from produce import exemplars as E, pipeline as PL, viz


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--exemplars", default="config/exemplars.json")
    ap.add_argument("--image-root", default="data/images")
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--repeat", type=int, default=1, help="repeat runs for timing")
    a = ap.parse_args(argv)

    cfg = Config.load(a.config or None, a.set)
    es = E.load(a.exemplars, cfg, a.image_root)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.out, "annotated"), exist_ok=True)

    files = sorted(f for f in glob.glob(os.path.join(a.images, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    all_t = []
    for f in files:
        stem = os.path.splitext(os.path.basename(f))[0]
        res = PL.run(f, es, cfg)
        for _ in range(a.repeat - 1):
            res = PL.run(f, es, cfg)
        all_t.append(res.timings)
        named = {k: v for k, v in res.counts.items() if k != "unknown"}
        print(f"{stem[:46]:46s} " + " ".join(f"{k}={v}" for k, v in sorted(named.items()))
              + f" unknown={res.counts.get('unknown',0)}"
              + f"  {res.timings['total_ms']:.0f} ms")
        json.dump({"image": f, "size": [res.image.shape[1], res.image.shape[0]],
                   "counts": res.counts,
                   "timings_ms": {k: round(v, 2) for k, v in res.timings.items()},
                   "detections": [d.as_dict() for d in res.dets]},
                  open(os.path.join(a.out, stem + ".json"), "w", encoding="utf-8"), indent=1)
        cv2.imwrite(os.path.join(a.out, "annotated", stem + ".jpg"),
                    viz.draw(res.image, res.dets, cfg, res.counts))
    if all_t:
        keys = list(all_t[0])
        print("\nmean timing (ms): " + ", ".join(
            f"{k}={sum(t[k] for t in all_t)/len(all_t):.1f}" for k in keys))
    return 0


if __name__ == "__main__":
    sys.exit(main())
