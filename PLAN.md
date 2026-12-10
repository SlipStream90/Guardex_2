# Plan of action — finding apples and oranges in one photograph

## Short version

1. **Search by voting, not by sliding.** Radial symmetry finds round things in one pass over the edges.
2. **Measure extent twice, by unrelated means** — a watershed flood and a radial edge fit — because they fail on different fruit.
3. **Never let the search and the classifier share an assumption.** That is how a system goes blind and stays confident.
4. **Describe with four weak blocks**, not with hue alone: hue is the obvious feature and the one that breaks.
5. **Split touching fruit on visible edges**, never on a size prior.
6. **Refuse.** Two gates — absolute distance and margin — before any class is asserted.
7. **Measure against hand-drawn truth**, and report the number that is held out, not the flattering one.

---

## The problem, restated

A new product arrives on the line tomorrow. There is no labelled data, no time
to train, and no GPU. There is one photograph and an operator who can crop a
few examples out of it. Find every instance of two classes and say how sure
you are.

The constraint that shapes everything is **no pretrained model of any kind** —
no detector, no backbone, no embedding. So the system cannot learn what an
apple looks like in general. It can only be told what *these* apples look like,
from a handful of patches, and must get the rest from geometry and from
colour physics.

## Approach

**1. Search.**
A sliding window over positions and scales would evaluate tens of thousands of
descriptors per frame — seconds on an ARM core. Radial symmetry voting (Loy &
Zelinsky) costs one vote per strong edge pixel per radius and deposits those
votes directly on candidate centres. Cost does not grow with the number of
objects. It votes on **chroma** rather than luminance, because fruit is
brighter than the gaps between it but darker than a white bowl — a luminance
vote changes polarity inside one image, a chroma vote does not.

**2. Extent, measured two ways.**
The vote is reliable about *where* and useless about *how big* (its per-radius
maps are blurred in proportion to their own radius, which biases the arg-max to
the smallest radius in the set). So extent is measured separately, twice:
a marker-controlled **watershed**, which floods to the real colour boundary and
handles occlusion; and a **radial edge fit**, which casts rays from the centre,
takes the median crossing of the strongest edge, and re-centres on the result.
They fail on different fruit — the flood runs away when a fruit matches the
bowl behind it, the rays stop at an occluder — so both are proposed and the
decision stage arbitrates.

**3. Describe.**
Four blocks, weighted in config: CIELAB chroma statistics, a saturation-weighted
hue histogram, rotation-invariant LBP (orange peel is pitted, apple skin is
not), and shape (extent, solidity, eccentricity, radial-profile variation).
Specular and shadowed pixels are excluded from the **colour** blocks and kept
in the **shape** blocks — a highlight is part of the fruit's silhouette but
carries no colour information.

**4. Decide, or refuse.**
Nearest exemplar, with an absolute distance gate and a margin gate. Fail either
and the answer is `unknown`. A negative class may be supplied — limes beside
the apples — so that known-but-uncounted produce is matched to itself instead
of to the nearest apple.

**5. Prove it.**
Ground truth drawn by hand off a coordinate grid, verified by rendering it back
over the image. Exemplars taken from one photograph; the headline number comes
from the four scenes that supplied none.

## Deliverables

| | |
|---|---|
| `produce/` | the finder, importable and runnable |
| `config/exemplars*.json` | the operator's crops |
| `data/labels/` | hand-drawn ground truth |
| `tools/run_set.py` | run over a directory |
| `tools/evaluate.py` | score against ground truth |
| `tools/bench.py` | timing per stage and per resolution |
| `NOTES.md` | what actually happened, including what failed |
