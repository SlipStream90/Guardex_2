# A few lines in my own words

The brief says "no pretrained model", and the honest way to read that is not
"use older techniques" but **"you are not allowed to know what an apple looks
like."** Everything the system knows about this product comes from a handful of
patches an operator cropped this morning. That reframing decided the design: as
little as possible should depend on the exemplars, and whatever does should be
a small, auditable thing.

I did not follow that rule, and it cost me the first day.

**The first version proposed regions by gating on the exemplar colour model —
the same model that later decides the class.** It found oranges beautifully. It
was blind to every pale apple in the bowl. And because the proposer and the
classifier agreed with each other, every diagnostic I had looked fine: high
confidences, clean masks, sensible counts. This is a mistake I had made once
already, on an earlier conveyor-monitoring project, repeated almost exactly.
Two stages sharing one wrong assumption confirm each other, and the system
cannot notice. What caught it was not a
metric. It was putting the foreground mask next to the photograph and seeing a
hole where the pink apple was.

So the search now never consults the exemplars. The one exception is a single
scalar — the object scale — and that exception is itself a story. My first
foreground was Otsu on chroma, which is beautifully product-agnostic and
swallows a wooden bowl whole, because a wooden bowl is every bit as chromatic
as an orange. The distance transform then peaked on the bowl, the estimated
fruit radius came out at **96 px against a true 52**, the markers were spaced
twice too far apart, and several fruit shared one marker. Measuring the scale
on the tight exemplar gate instead fixed it, and the bias that introduces turns
out to be geometric and stable (the gate is an eroded fruit, consistently
0.53–0.62 of true radius), so one constant corrects it.

**Second lesson: do not trust a vote about something it was never measuring.**
The radial symmetry transform is excellent at saying *where* a round object is
and hopeless at saying how big. Its per-radius maps are each blurred in
proportion to their own radius, which costs the large radii peak amplitude, so
the arg-max is biased hard to the smallest radius in the set — it reported
**r = 19 px for fruit of radius 60**. I nearly "fixed" this with a
scale-normalisation constant. The better answer was to stop asking the vote a
question it cannot answer, and measure extent from the pixels instead: a
watershed flood and a radial edge fit, which fail on different fruit.

**Third: some errors cannot be cleaned up downstream.** I seeded the splitting
watershed with every raw symmetry peak, which cut single fruit into a dozen
slivers. Non-maximum suppression could not merge them back, and for a reason I
should have seen immediately — a watershed partition is *disjoint*, so the
slivers have exactly zero overlap with one another. Each became its own
detection. False positives went to 74. Over-segmentation has to be prevented at
the seeding, not repaired afterwards.

**Fourth, and the one I am most pleased to have caught:** I wanted the system
to be able to notice a product its exemplars do not cover, so I made it emit a
detection wherever radial symmetry found a round object outside the colour
gate. Precision fell to **0.03**. The instinct was right and the mechanism was
wrong: a system should report that it may be blind, not manufacture fruit to
prove it. It now raises a warning and counts nothing.

## What the numbers actually say

Held out on the four scenes that supplied no exemplars at all: **precision
0.37, recall 0.50**. That single figure hides the only interesting thing about
it, which is how lopsided it is:

- **oranges: recall 0.91, and 100% of well-proposed oranges are labelled
  correctly.** For oranges this works.
- **apples: recall 0.24.** Half of the apples that *are* found correctly get
  called oranges.
- **limes: 5 of 6 are asserted to be apples** — confidently, because with only
  apple and orange in the bank the nearest exemplar to a lime is a green apple
  and the margin gate sees a clean decision.

That is the brief's own warning arriving on schedule. Hue separates oranges
from everything else; it does not separate a yellow apple from an orange, or a
lime from a green apple. My four descriptor blocks were supposed to carry the
load that hue cannot, and on this evidence they do not carry enough of it.

Two things fix the lime confusion outright, and it is worth being clear about
which is which. Cropping one lime patch as a **negative class** takes lime
errors from 5 to 0 and doubles apple precision — but those patches come from a
scored image, so that number is in-sample and is reported separately, never as
the headline. The refusal machinery on its own does **not** fix it: a lime is
not far from a green apple, so no absolute-distance gate catches it without
throwing away real apples too.

**The confidence is not well calibrated, and I would not ship it as a number.**
Raising the threshold from 0 to 0.7 moves precision only from 0.36 to 0.52
while recall falls by a third. It ranks weakly. It is honest about *refusing*
— no refusal in the whole set landed on a real apple or orange — but the value
attached to an assertion should be read as "it passed two gates", not as a
probability.

## On the ground truth

I hand-drew every box off a coordinate grid and then rendered them back over
the photographs to check them, because earlier work taught me that an
independent check has to be independent in its *input*, not just its method.
Labelling from the detector's own proposals would have been faster and would
have quietly scored the system against its own opinions.

Two decisions are worth recording. One image — a faded photographic print of a
fruit bowl — is **not** in the evaluation set, because I could not confidently
say whether two of its fruits were red oranges or apples. Labelling it anyway
would have manufactured ground truth, and a wrong label is worse than a missing
one. And in `pommes_et_oranges` the second bowl of red apples is marked an
**ignore region** rather than guessed at: the fruit there is cut by the frame
and heavily mutually occluded, and I could not read the boundaries off
reliably.

## What I would do next

Not more parameter tuning — I have already taken about four points of F1 that
way and the sweep was done on the labelled set, which is disclosed in the
README and is a real limitation. The gap is apple **recall**, and it is a
proposal failure, not a classification one: only 55% of apples are proposed at
IoU 0.5 at all. Pale, matte, low-chroma fruit is simply not winning enough
symmetry votes. The next thing I would try is voting on a gradient-orientation
channel that does not depend on chroma at all, and an ellipse fit rather than a
circle fit, since apples are visibly taller than they are wide and a circle
costs real overlap on exactly the class that is failing.
