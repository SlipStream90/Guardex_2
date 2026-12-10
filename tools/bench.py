"""Timing on this machine, per stage and per working resolution."""
from __future__ import annotations
import argparse, glob, os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from produce.config import Config
from produce import exemplars as E, pipeline as PL


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default="data/images")
    ap.add_argument("--exemplars", default="config/exemplars.json")
    ap.add_argument("--image-root", default="data/images")
    ap.add_argument("--sizes", default="480,640,800,1024")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args(argv)

    files = sorted(f for f in glob.glob(os.path.join(a.images, "*"))
                   if f.lower().endswith((".jpg", ".jpeg", ".png")))
    print(f"machine : {platform.processor() or platform.machine()}")
    print(f"python  : {platform.python_version()}   opencv: {cv2.__version__}")
    print(f"threads : cv2.getNumThreads()={cv2.getNumThreads()}")
    print(f"images  : {len(files)}, {a.reps} repetitions each\n")
    print(f"{'long side':>10}{'prepare':>9}{'propose':>9}{'classify':>10}{'nms':>7}"
          f"{'total':>9}{'median':>9}{'fps':>7}")
    for size in [int(s) for s in a.sizes.split(",")]:
        cfg = Config.load(None, [f"image.long_side={size}"])
        es = E.load(a.exemplars, cfg, a.image_root)
        acc: dict[str, list] = {}
        totals = []
        for f in files:
            PL.run(f, es, cfg)                      # warm caches
            for _ in range(a.reps):
                r = PL.run(f, es, cfg)
                for k, v in r.timings.items():
                    acc.setdefault(k, []).append(v)
                totals.append(r.timings["total_ms"])
        m = {k: statistics.mean(v) for k, v in acc.items()}
        print(f"{size:>10}{m['prepare_ms']:>9.1f}{m['propose_ms']:>9.1f}"
              f"{m['describe_classify_ms']:>10.1f}{m['nms_ms']:>7.1f}"
              f"{m['total_ms']:>9.1f}{statistics.median(totals):>9.1f}"
              f"{1000.0/m['total_ms']:>7.2f}")
    print("\nAll figures are milliseconds per image, mean over images and repetitions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
