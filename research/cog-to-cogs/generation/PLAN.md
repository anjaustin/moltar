# What can the cellular fabric generate?

## Question and scope

Start with a text generator. Can the [cellular rule](../../../archive/research/ca_routing/README.md)
and its previously specified timed copies learn a conditional distribution,
produce a sequence from it and recognize the end? Can they also execute a
component of Moltar at its real input width? Distinguish all three claims
from reproducing a trained neural network.

This is an exploratory construction on the host. No model updates, new
inference from a checkpoint, phone runs, retrieval, session operations or
production changes. Hold the cellular sources and previous ledgers fixed.
Use Python's standard library. Freeze this design, executable code and
input digests before the comparison. Preserve any failed comparisons and
separate corrections. The existing answer and replication gates still
apply to any future proposal to change Moltar.

## 1. A small, complete language

Use IDs 0 for end and 7 for start. Permute IDs 1–6 over the six words in
`red blue lights flash glow sometimes` in all 720 ways. Use both assignments
of `flash` and `glow` to `red` and `blue`. For one assignment the training
text is:

```text
red lights flash
red lights flash sometimes
blue lights glow
blue lights glow sometimes
```

The other assignment exchanges the two verbs throughout. Include every
transition from start through end. In a separate stress test **refit** on
`red lights sometimes flash` and `blue lights sometimes glow`, and on the
verb exchange. The intervening word moves the distinction out of reach.
These are designed languages. This experiment measures whether a model
can represent its training distribution and where it loses information.
It cannot measure transfer to new prose.

* Learn integer counts for each next token given the last token, optionally
  retaining one bit of the token immediately before it. Before the starting
  symbol the extra bit is zero. Test no bit, the lowest bit and a learned
  choice among no bit and the three ID bits. This small feature family is
  supplied. Select by minimizing the number of unordered training pairs with
  the same context and different targets. Break ties in the order none,
  low, middle, high. Freeze counts and feature choice for generation.
* Generate from start. Also condition on each of the two colors. Greedy
  decoding chooses the lowest ID among maxima. In these languages every
  observed row has either one successor or two equally frequent successors.
  At a tie, one supplied fair bit selects either endpoint. Require an exact
  frequency check for **every** row before treating this as sampling.
  Enumerate the full probability tree to end. Detect a cycle as a failure
  of this finite proof of termination. Never force an end at a given length.
* Compare every updated total and final count table to direct counting,
  selection to a separate comparison of training pairs, and all decoder
  transitions to the reference. Report identical learned tables under the
  verb exchange, exact matches to the empirical sentence distribution,
  probability assigned to training sentences, greedy verb accuracy for
  both prompts and whole pairs, and generated lengths. Preserve failures.
* The host supplies the text codec, token boundaries, feature candidates,
  clock, copies, storage between calls and sampler inputs. Use the cell
  rule for the data-dependent decisions. Check the batched execution
  against literal pulse programs, including a complete training and
  generation example. Count sites, clocks and copies for the construction.

## 2. Moltar's actual selection problem

Use all 225 frozen rows of 65,536 binary32 scores from the earlier
[binding sweep](../bedrock/BINDING.md). The outcomes of that study are
already known. Start at the scores: no reconstruction of the preceding
neural operations is implied. Check archive and member digests and confirm
shape. Handle only finite scores. Compare adjacent pairs, retaining the
left on equality, including signed zero. Propagate both winning IDs and
scores. Check every final ID against a separate full scan and the
published ledger. Separate naturally reached positions from diagnostic
prefixes. Report disagreements, including any effect of ties.

Repeat after truncating each binary32 fraction from 23 to 7 bits. Count
changed winners and ties for first. Test whether consulting the original
scores only among the tied maxima recovers exact selection. Keep the
precision test separate from the checkpoint's actual quantization.

## Limits on inference

Distinguish the bare rectangle, the augmented system with clocks and
timed copies, and a practical device. An exact finite construction can
be unworkably large. Matching a selected ID says nothing about the truth
of the resulting statement. No extrapolation of speed, energy, storage,
generalization or semantic competence from this experiment.
