"""Score the produce finder against hand-drawn ground truth.

Matching rules, stated plainly because the numbers mean nothing without them:

* a detection matches a ground-truth box of the **same class** at IoU >= 0.5,
  greedily, highest confidence first;
* **limes are negatives.** They are labelled in the ground truth but the system
  is not asked to find them, so a missed lime is not a miss. A lime that is
  asserted to be an apple or an orange is a false positive, and is also counted
  separately, because that particular error is the one the method is most
  likely to make;
* **ignore regions** (heavily occluded clusters whose boundaries could not be
  read off reliably) are excluded: a detection lying mostly inside one is
  dropped before scoring, and no ground truth is taken from inside one;
* **refusals** ("unknown") are counted and reported but are neither a true nor
  a false positive. A refusal that sits on a real apple or orange is reported
  as well, under ``refused_on_fruit`` - that is the price of the refusal, and
  hiding it would make the precision figure flattering and meaningless.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

POSITIVE = ("apple", "orange")


def _iou(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(ua, 1e-9)


def _ioa(a, b):
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix1 - ix0), max(0.0, iy1 - iy0)
    return (iw * ih) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def score_one(gt: dict, det: dict, iou_thr: float) -> dict:
    W, H = det["size"]
    gts = [{"cls": b["cls"],
            "box": [b["xyxy"][0] * W, b["xyxy"][1] * H, b["xyxy"][2] * W, b["xyxy"][3] * H],
            "used": False} for b in gt["boxes"]]
    ign = [[r[0] * W, r[1] * H, r[2] * W, r[3] * H] for r in gt.get("ignore", [])]

    dets = [d for d in det["detections"]]
    dets = [d for d in dets if not any(_ioa(d["bbox"], r) >= 0.7 for r in ign)]
    dets.sort(key=lambda d: -d["conf"])

    res = {c: {"tp": 0, "fp": 0, "fn": 0} for c in POSITIVE}
    lime_conf = 0
    refused = 0
    refused_on_fruit = 0

    for d in dets:
        if d["cls"] not in POSITIVE:
            refused += 1
            hit = any(g["cls"] in POSITIVE and _iou(d["bbox"], g["box"]) >= iou_thr
                      for g in gts)
            refused_on_fruit += int(hit)
            continue
        best, best_i = None, 0.0
        for g in gts:
            if g["used"] or g["cls"] != d["cls"]:
                continue
            i = _iou(d["bbox"], g["box"])
            if i > best_i:
                best, best_i = g, i
        if best is not None and best_i >= iou_thr:
            best["used"] = True
            res[d["cls"]]["tp"] += 1
        else:
            res[d["cls"]]["fp"] += 1
            if any(g["cls"] == "lime" and _iou(d["bbox"], g["box"]) >= iou_thr for g in gts):
                lime_conf += 1

    for g in gts:
        if g["cls"] in POSITIVE and not g["used"]:
            res[g["cls"]]["fn"] += 1

    res["_meta"] = {"refused": refused, "refused_on_fruit": refused_on_fruit,
                    "lime_called_fruit": lime_conf,
                    "gt_counts": {c: sum(1 for g in gts if g["cls"] == c)
                                  for c in set(g["cls"] for g in gts)}}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="data/labels")
    ap.add_argument("--dets", required=True, help="directory of per-image detection JSON")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--only", default="", help="comma-separated image stems to score")
    ap.add_argument("--exclude", default="", help="comma-separated image stems to skip")
    ap.add_argument("--json-out", default="")
    a = ap.parse_args(argv)

    only = {s for s in a.only.split(",") if s}
    excl = {s for s in a.exclude.split(",") if s}
    tot = {c: {"tp": 0, "fp": 0, "fn": 0} for c in POSITIVE}
    meta = {"refused": 0, "refused_on_fruit": 0, "lime_called_fruit": 0}
    rows = []

    for lp in sorted(glob.glob(os.path.join(a.labels, "*.json"))):
        stem = os.path.splitext(os.path.basename(lp))[0]
        if only and stem not in only:
            continue
        if stem in excl:
            continue
        dp = os.path.join(a.dets, stem + ".json")
        if not os.path.exists(dp):
            print(f"  (no detections for {stem}, skipped)", file=sys.stderr)
            continue
        gt = json.load(open(lp, encoding="utf-8"))
        det = json.load(open(dp, encoding="utf-8"))
        r = score_one(gt, det, a.iou)
        rows.append((stem, r))
        for c in POSITIVE:
            for k in ("tp", "fp", "fn"):
                tot[c][k] += r[c][k]
        for k in meta:
            meta[k] += r["_meta"][k]

    def pr(d):
        p = d["tp"] / max(d["tp"] + d["fp"], 1e-9)
        rc = d["tp"] / max(d["tp"] + d["fn"], 1e-9)
        f = 2 * p * rc / max(p + rc, 1e-9)
        return p, rc, f

    print(f"\nIoU threshold {a.iou}, {len(rows)} image(s)\n")
    print(f"{'image':46s} {'class':7s} {'TP':>3} {'FP':>3} {'FN':>3}")
    for stem, r in rows:
        for c in POSITIVE:
            print(f"{stem[:46]:46s} {c:7s} {r[c]['tp']:3d} {r[c]['fp']:3d} {r[c]['fn']:3d}")
    print(f"\n{'class':8s} {'TP':>4} {'FP':>4} {'FN':>4} {'precision':>10} {'recall':>8} {'F1':>7}")
    for c in POSITIVE:
        p, rc, f = pr(tot[c])
        print(f"{c:8s} {tot[c]['tp']:4d} {tot[c]['fp']:4d} {tot[c]['fn']:4d} "
              f"{p:10.3f} {rc:8.3f} {f:7.3f}")
    allc = {k: sum(tot[c][k] for c in POSITIVE) for k in ("tp", "fp", "fn")}
    p, rc, f = pr(allc)
    print(f"{'BOTH':8s} {allc['tp']:4d} {allc['fp']:4d} {allc['fn']:4d} "
          f"{p:10.3f} {rc:8.3f} {f:7.3f}")
    print(f"\nrefusals: {meta['refused']} "
          f"(of which {meta['refused_on_fruit']} sat on a real apple or orange)")
    print(f"limes asserted to be apple/orange: {meta['lime_called_fruit']}")

    if a.json_out:
        os.makedirs(os.path.dirname(a.json_out) or ".", exist_ok=True)
        json.dump({"iou": a.iou, "per_class": tot, "overall": allc, "meta": meta,
                   "per_image": {s: r for s, r in rows}},
                  open(a.json_out, "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
