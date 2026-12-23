# What persists after the bus letter?

**RAW.** On the 64 fixed questions the natural and counterfactual letters
always produce the same next token, ` leaves`. A [previous test](READOUT.md)
of attention outputs through the clock choice failed to reproduce either
the whole continuation or the exact choice logits on every trial.

**NODES.** At the input to ` leaves`, cross three sets of persistent
quantities from the same question's two letter runs. These are the letter
row in the attention keys, the letter row in the values (six layers each),
and the most recent input of each of ten short convolutions. Save the
original rows from the two runs and check the older convolution lane.
Change only these saved quantities, before they are read on ` leaves`.
Recompute the current row and everything else downstream. Test all eight
combinations, and each layer individually and omitted from the whole set.
Also test keys and values of block 8 separately. No edits after this step.

**REFLECT.** Keep the question and the actual letter consumed by the
decoder fixed in each transplant. Verify the two empty and two complete
transplants per question against their corresponding controls including
all vocabulary scores after ` leaves` and at every subsequent sample.
Stop on a disagreement. Reproduce the earlier unedited suffixes and two
decision logits. Check a sanitizer pair and score first clock, damage to
invariant clocks, full suffix, and full decision-logit equivalence separately.

**SYNTHESIZE.** A complete exchange should account for all continuing
effects of the letter. One family alone would suffice if it passed the
same checks on all 128 directions. An omission test measures dependence
in the presence of the other donor streams. None of the false feedback
runs count as task successes. This test cannot identify the upstream
origin of the information read when producing the letter.
