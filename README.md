# produce — finding every apple and orange in one photograph, with no learned detector

A new product arrives on the line tomorrow. There is no labelled data, no time
to train, no GPU. There is one photograph and an operator who can crop four or
five examples out of it. This finds and labels every instance of two produce
classes, boxes them, and attaches a confidence — or refuses.

**No pretrained model of any kind.** No YOLO/SSD/DETR/SAM/OWL-ViT, no CNN
backbone, no embedding, no weights file, nothing downloaded at run time. The
only thing fitted to data is a nearest-neighbour bank built from the operator's
patches. `requirements.txt` has no torch, no tensorflow, no onnxruntime.

```powershell
python -m produce.app --image data/images/pommes_et_oranges.jpg --exemplars config/exemplars.json --image-root data/images --out out/demo.jpg
```

```
image   : data/images/pommes_et_oranges.jpg
working : 640x480 px
proposals: 10
counts  : apple=1, orange=6
          unknown=1, other=0 (reported, not counted)
warning : 1 round object(s) outside the exemplar colour gate - the exemplar
          bank may not cover everything on this line
timing  : prepare_ms=23.0, propose_ms=319.3, describe_classify_ms=33.6,
          nms_ms=0.1, total_ms=375.9
```

---

## Results — measured, not claimed

Every number below comes from a real run of the command above over the images
in `data/images`, scored by `tools/evaluate.py` against ground
truth I drew by hand. Nothing here is estimated.

**Headline — the four scenes that supplied no exemplars at all** (IoU 0.5):

| class | TP | FP | FN | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| apple | 5 | 6 | 12 | 0.455 | 0.294 | 0.357 |
| orange | 9 | 4 | 2 | **0.692** | **0.818** | **0.750** |
| both | 14 | 10 | 14 | 0.583 | 0.500 | 0.538 |

**All five labelled scenes** (adds the scene the exemplars were cropped from):

| class | TP | FP | FN | precision | recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| apple | 6 | 6 | 16 | 0.500 | 0.273 | 0.353 |
| orange | 14 | 5 | 5 | 0.737 | 0.737 | 0.737 |
| both | 20 | 11 | 21 | 0.645 | 0.488 | 0.556 |

Refusals: 5, of which 1 sat on a real apple or orange.
Limes asserted to be an apple or an orange: **4**.

**Read the asymmetry, not the average.** Oranges work: 0.82 recall, and every
orange that is proposed well is labelled correctly. Apples do not: 0.29 recall,
and roughly half of the apples that *are* found get called oranges. The average
of those two is not a description of anything.

Where the errors are, split by stage (all five scenes):

| class | ground truth | proposed at IoU 0.5 | correctly labelled, given a good proposal |
|---|---:|---:|---:|
| apple | 22 | 12 (55%) | 6 (50%) |
| orange | 19 | 15 (79%) | 15 (**100%**) |
| lime | 9 | 6 (67%) | 0 — five of six asserted to be *apples* |

So apple failure is **mostly a search failure** (45% are never proposed), with a
classification failure on top of it. Orange classification is not the problem
at all.

### Limes: the failure the brief predicted

With only apple and orange in the bank, the nearest exemplar to a lime is a
green apple, the margin gate sees a clean decision, and the system confidently
says "apple". The refusal machinery does **not** save it — a lime genuinely is
close to a green apple, so no distance gate catches it without discarding real
apples too.

Cropping one lime patch as a **negative class** is the operator's fix:

| configuration | lime errors | apple precision | overall P / R / F1 |
|---|---:|---:|---|
| apple + orange only | 4 | 0.500 | 0.645 / 0.488 / 0.556 |
| + two lime negatives | **0** | 0.571 | 0.577 / 0.366 / 0.448 |

Negatives eliminate the lime errors outright and raise apple precision, and
they cost overall recall, because the negative class also feeds the colour gate
that sets object scale. **Those lime patches are cropped from a scored image,
so this row is in-sample** and is shown here as a separate experiment, never as
the headline.

### Confidence is weakly calibrated — do not read it as a probability

| min confidence | precision | recall |
|---|---:|---:|
| 0.0 | 0.333 | 0.488 |
| 0.3 | 0.327 | 0.415 |
| 0.5 | 0.350 | 0.341 |
| 0.7 | 0.520 | 0.317 |

*(measured on an earlier configuration; the shape is what matters)*

Raising the bar from 0 to 0.7 buys about 19 points of precision and costs a
third of the recall. It ranks weakly. Treat the number as "this passed two
gates", not as a probability. The refusals themselves are well behaved: of 5
refusals across the set, only 1 landed on a real apple or orange.

### Ablations

All five labelled scenes. **One detection is worth about 0.02 F1 here**, so
differences under ~0.04 are one or two objects and should not be over-read.

| configuration | precision | recall | F1 |
|---|---:|---:|---:|
| **default** | 0.645 | 0.488 | **0.556** |
| hue histogram only (no Lab, LBP or shape) | 0.714 | 0.488 | 0.580 |
| no highlight/shadow masking | 0.656 | 0.512 | 0.575 |
| no LBP texture block | 0.645 | 0.488 | 0.556 |
| chroma voting channel only | 0.625 | 0.488 | 0.548 |
| no refusal gates | 0.583 | 0.512 | 0.545 |
| no distance-transform markers | 0.655 | 0.463 | 0.543 |
| no shape block | 0.588 | 0.488 | 0.533 |
| luminance voting channel only | 0.708 | 0.415 | 0.523 |
| no illuminant normalisation | 0.500 | 0.439 | 0.468 |
| **+ radial circle fit** | 0.357 | 0.488 | **0.412** |

Two of these are uncomfortable and are reported because they are true:

- **Hue alone scores at least as well as my full four-block descriptor.** The
  extra blocks were argued for on good grounds — hue cannot separate a yellow
  apple from an orange — and on this evidence they are not earning their place.
  The gap is about one detection, so the honest statement is "no measured
  benefit", not "hue is better". LBP in particular changes nothing at all.
- **Illuminant normalisation is the one preprocessing step that clearly pays**
  (0.468 → 0.556, four or five detections).

The radial circle fit is the most instructive row: judged on **proposal**
recall it is clearly better (26 of 41 fruit found versus the watershed's 22);
judged end to end it is clearly worse, at identical final recall, because its
extra circles survive suppression as duplicates and false positives. A stage
can improve the metric it is measured on and still damage the system around it.
It is kept in the code, off, with the numbers attached.

---

## Timing

`python tools/bench.py`, 8 images, 3 repetitions each, on this machine:
AMD Ryzen (16 threads available to OpenCV 5.1), Python 3.15.

| long side | prepare | propose | describe+classify | NMS | **total** | fps |
|---:|---:|---:|---:|---:|---:|---:|
| 480 px | 17.9 | 131.1 | 22.4 | 0.1 | **171.4 ms** | 5.8 |
| 640 px | 23.7 | 272.4 | 39.5 | 0.1 | **335.8 ms** | 3.0 |
| 800 px | 33.5 | 443.4 | 59.7 | 0.2 | **536.8 ms** | 1.9 |

All milliseconds per image. The default is 640 px.

**These assume an otherwise idle machine, and that matters more than I
expected.** An earlier run of the same benchmark, on the same code and the same
hardware but with other work running alongside it, measured 276.6 / 576.5 /
942.6 ms — about **1.7× slower across the board**. Neither run is wrong. If you
are sizing hardware from these figures, treat ~1.7× as the contention margin
already observed on one machine, rather than reading the fast column as a
guarantee.

**What this would cost on an ARM edge box.** This is an *estimate* and is
labelled as one — no ARM hardware was available to this session, so it has not
been measured, and the reasoning is shown so you can disagree with it. Cost is
dominated by `propose`, which is ~80% radial-symmetry voting: dense NumPy and
OpenCV work over the whole frame, memory-bandwidth bound rather than
branch-heavy. Two factors compound. A Cortex-A72 (Raspberry Pi 4) core is
typically 3–5× slower than a desktop Zen core on such work; and the desktop
figure above used up to 16 OpenCV threads against the Pi's 4, though neither
scales linearly, so the practical thread penalty is perhaps 2–3× rather than
4×. Combining those gives a plausible **6–15× overall**, so **640 px would land
somewhere around 2–5 s per image and 480 px around 1–2.5 s on a Pi-4-class
board.** That is comfortable for the actual duty cycle here — a still
photograph of a tray or a crate — and far too slow to run per-frame on a moving
line. Treat it as an order of magnitude pending a real measurement.

Levers, in the order I would pull them: drop `image.long_side` (cost is roughly
quadratic); cut `frst.radii_steps` from 7; set `frst.channel=chroma` to halve
the voting work for ~0.01 F1 on this set.

---

## Method

Four stages. The full argument is in [PLAN.md](PLAN.md); the short version:

**1. Search — vote, don't slide.** A sliding window over position and scale
would evaluate tens of thousands of descriptors per image. The fast radial
symmetry transform (Loy & Zelinsky) casts one vote per strong edge pixel per
radius and lands it on a candidate centre; cost does not grow with the number
of objects. It votes on **chroma**, not luminance, because fruit is brighter
than the gaps between it but darker than a white bowl — a luminance vote
changes polarity inside a single image.

**2. Extent — measure it, don't ask the vote.** The symmetry vote is reliable
about *where* and useless about *how big*: its per-radius maps are each blurred
in proportion to their own radius, so the arg-max is biased hard to the
smallest radius in the set (it reported r = 19 px for fruit of radius 60).
Extent comes instead from a **marker-controlled watershed** on the colour
image, with markers from the symmetry peaks plus distance-transform maxima for
fruit the vote missed.

**3. Describe — four blocks, because hue is not enough.** Saturation-weighted
hue histogram, CIELAB chroma statistics, rotation-invariant LBP, and shape
(extent, solidity, eccentricity, radial-profile variation). Specular and
shadowed pixels are dropped from the **colour** blocks and kept in the **shape**
blocks: a highlight carries no colour information but is certainly part of the
silhouette. (See the ablations for how much of this is actually earning its
keep — less than I expected.)

**4. Decide, or refuse.** Nearest exemplar with two gates: an absolute distance
and a margin between best and runner-up. Fail either and the answer is
`unknown`, drawn as a dashed grey box and counted separately. A negative class
may be supplied for produce that is present but not counted.

### Cases the brief asked about

- **Touching or overlapping fruit** — marker-controlled watershed cuts along
  the real intensity ridge between two fruit. Size never justifies a cut on its
  own, the same rule an earlier conveyor-monitoring project arrived at.
- **Specular highlights** — a highlight is colourless, so it falls out of any
  chromatic mask and punches a hole through a glossy fruit. Highlights are
  added back to the foreground and interior holes are filled, so solidity and
  the radial profile stay meaningful; the highlight pixels are still excluded
  from the colour statistics.
- **Shadows and cast colour** — shades-of-grey illuminant normalisation
  (Minkowski p=6, not grey-world: a crate of oranges *is* mostly orange, and
  grey-world would neutralise exactly the signal we need). This is the single
  most valuable preprocessing step measured.
- **Red apple vs orange** — handled badly, and measured: half the well-proposed
  apples are called oranges. See the per-stage table.
- **Partial occlusion at the frame edge** — regions clipped by the border are
  kept rather than discarded.

---

## Repository layout

| path | what |
|---|---|
| `produce/config.py` | every tunable, typed nested dataclasses, JSON + `--set a.b=c` |
| `produce/imaging.py` | illuminant normalisation, highlight/shadow masks, radial symmetry |
| `produce/propose.py` | the search: foreground, scale, markers, watershed |
| `produce/features.py` | the four descriptor blocks and the distance between them |
| `produce/exemplars.py` | the operator's patches: colour gate + descriptor bank |
| `produce/classify.py` | nearest exemplar, refusal gates, mask-based NMS |
| `produce/pipeline.py` / `app.py` | orchestration and CLI |
| `config/exemplars*.json` | the patches themselves |
| `data/images/` | the evaluation photographs |
| `data/labels/` | hand-drawn ground truth |
| `data/ATTRIBUTION.md` | every source image, licence and author |
| `tools/run_set.py` | run over a directory |
| `tools/evaluate.py` | score against ground truth |
| `tools/bench.py` | timing per stage and resolution |
| `tools/check_no_models.py` | proves the no-pretrained-model rule mechanically |

Config is JSON plus CLI overrides:

```powershell
python -m produce.app --image photo.jpg --exemplars config/exemplars.json --set image.long_side=480 --set classify.min_conf=0.3
```

---

## Limits

Read this section before quoting any number above.

1. **These are not my photographs.** The brief asked for one photograph of 4–5
   apples and 4–5 oranges. No camera was available to this session, so a small
   licence-clean dataset was downloaded from Wikimedia Commons instead, at the
   user's direction. Every source, licence and author is recorded in
   `data/ATTRIBUTION.md`. **If you supply a photograph of your own
   line, re-run the same command against it** — nothing in the method is fitted
   to these images beyond the exemplar patches and the two caveats below.
2. **The evaluation set is small: 5 images, 50 hand-drawn boxes, 41 of them
   apples or oranges.** One detection is worth about 0.02 F1. Treat every
   figure as indicative, and treat differences under ~0.04 F1 as noise.
3. **Three of the five scenes are the same bowl from three viewpoints.** They
   are not three independent scenes, and the effective diversity of the set is
   closer to three scenes than five.
4. **Two constants were fitted to the labelled set**, which is training on
   test, in a small way: the NMS thresholds (`nms_iou`, `nms_containment`) were
   chosen by sweeping them on the labelled images, worth about 0.04 F1. The
   scale-correction constant `seg.scale_gain = 1.62` was calibrated on the
   exemplar-source photograph only, not on the held-out scenes.
5. **The ARM figures are estimated, not measured.** No ARM hardware was
   available. They are reasoned from the arithmetic profile and should be
   treated as an order of magnitude.
6. **Apple recall is poor (0.29) and this is not a tuning problem.** 45% of
   apples are never proposed at IoU 0.5. Pale, matte, low-chroma fruit does not
   win enough symmetry votes.
7. **The confidence value is weakly calibrated** and should not be read as a
   probability (table above).
8. **Unverified:** behaviour on genuinely different produce (bottles, cartons),
   under artificial line lighting, on a moving belt, at other camera heights, or
   with more than two classes. None of that was tested.
9. **One candidate image was dropped from the evaluation set** because I could
   not confidently hand-label it — a faded photographic print in which two
   fruits read equally as red oranges or apples. It is kept in
   `data/_rejected/` with the reason recorded, rather than guessed at.
10. **`pommes_et_oranges` contains an ignore region** — a second bowl of red
    apples, cut by the frame edge and heavily mutually occluded. Detections
    there are excluded from scoring rather than counted either way.

## Requirements, and proof of the no-model rule

`produce/` imports exactly two third-party modules — **cv2 and numpy** — and
the standard library. Nothing else. See `requirements.txt`, which also
lists what is deliberately absent and why.

The rule is checked mechanically rather than asserted:

```powershell
python tools/check_no_models.py
```

```
produce/ third-party imports: cv2, numpy
no deep-learning runtime imported, no learned OpenCV model used, no weights file present
PASS
```

It walks the package's syntax tree and fails on an import of any deep-learning
runtime (torch, tensorflow, onnxruntime, ultralytics, transformers, …), on any
weights-like file, and on OpenCV's *own* learned detectors — `cv2.dnn`,
`CascadeClassifier`, `FaceDetectorYN` and friends — which would break the rule
just as surely as importing torch would.

The pipeline also runs to completion with `socket.socket` replaced by a raising
stub, so nothing is fetched at import or at run time.
