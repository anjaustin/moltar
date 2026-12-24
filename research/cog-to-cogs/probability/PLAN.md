# Can a distribution over remembered outcomes generate a passage?

## RAW

The [split reader](../meta-plasticity/document/rails/README.md) with
class scores ended 1,816 of 1,893 responses naturally. It emitted no
unseen adjacent pair. The remaining 77 prompts ended in an unknown unit.
Of the 1,893 true continuations, 1,383 contain at least one unknown
unit (6,417 occurrences). Giving probability to every training unit
would still leave all 1,383 continuations at probability zero.

Train GEN from blank on the original pinned WikiText-2 raw training rows
in order, once. Keep MEM frozen. No changes to earlier results, evaluation
files, production paths or the official test split.

## NODES

Learn a probability of **where to draw**, then draw from the outcomes
at that address. Use the existing tree that splits on disagreement.
Keep the training bank at the previous END until the current row closes.
Read from the longest available suffix down to one unit. At depth zero
give each unit one count per distinct training predecessor, including
the reset predecessor. This includes END.

* `corpus`: the suffix addresses and depth-zero distribution above.
* `history`: at each depth first offer the outcomes after the same
  suffix earlier in this row. At depth zero offer the units of the row
  so far. GEN starts with the prompt and appends only to its own private
  sequence. Both models can read that sequence to address the corpus.
* `handoff`: use the frozen class-only document MEM forecast once when
  available, otherwise let `history` begin. All later choices are GEN's.
  Preserve the original deterministic `split` as the integration control.

Each nonempty address offers its **entire** empirical distribution.
Its class contains the source, the bit widths of depth, visits and number
of distinct outcomes, and whether the other source exists at that depth.
The class has two counts, take and pass. Starting at the longest match,
sample there with probability `(take+1)/(take+pass+2)`; otherwise go on.
The probability of a unit sums every way to produce it. A lower address
can still contribute to a unit found higher up.

Commit the available distributions and gate counts before revealing each
training outcome. On revelation increment pass until reaching the first
address containing the outcome; increment take there and stop. This
learns the frequency of first support. It does not guarantee optimal
probabilities when sources overlap. Train the two policies separately
on shared counts. Generated units never train either policy.

Passing every word address invokes spelling. Train another corpus tree
by the same rule on the Unicode scalar sequences of distinct observed
unit types in first-appearance order, each terminated by its own stop.
After its last address the base is uniform over that stop and all
Unicode scalars except the learned separator. Spelling a known unit
adds to that unit's mass. Spelling the empty unit differs from row END.
An unseen spelling has its own identity within the private sequence.

Use the switch circuits for count updates, routing, random bit generation
and rejection draws. The supplied xorshift32 seed and observed prefix
determine the draw stream. Use seed 1 for the primary run and report
seeds 2, 3 and 4 separately. No reranking, length limit, forced END,
repeat penalty or learning from generated material. Never interpret a
repeated word suffix as an exact cycle of a stochastic reader.

## REFLECT

Seal GEN before scoring. Use the existing validation rows and every
original eight-word prompt. Compare:

1. Does `history` assign more probability to the actual continuations
   than `corpus`? Measure the sum of negative log2 probabilities through
   END, bits per unit, and paired rows. Include every unknown spelling.
   Score both free distributions from the first unit; the optional
   handoff is a point decision and can give a true continuation zero mass.
2. Does `history` improve that score even on units absent from the
   earlier part of the row? Separate earlier and new targets, known
   pairs, unseen pairs, unknown spellings and END. Report the original
   nonblank count for sampled choices and keep MEM accuracy separate.
3. Does the handoff preserve every available first answer, finish the
   missing cases, and generate unseen transitions between *known* units?
4. Does it beat the split reader on the original prompt-word reuse
   measure without losing distinct words or increasing immediate repeats?
   Report all three, common-prompt differences, exact continuations
   including body rows, length, and completions with letters. Keep the
   first prompt as an unselected example.

## SYNTHESIZE

Separate support, probability, the quality of a single draw, and
coherence. Check the corpus tree against the old sealed state, the
switches against literal ticks, and the recorded probabilities and draws
with a separate arithmetic replay. Keep all responses and failures.
The mechanism, clocks, classes, priors, seed schedule and comparisons
are supplied. This is a sparse host simulation on the previously used
validation set.
