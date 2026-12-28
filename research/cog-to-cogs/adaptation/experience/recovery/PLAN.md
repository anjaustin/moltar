# P1: recover justified answers after an external memory defers

Freeze the design, input assignments, evaluation, parent hashes and code
before collecting new observations. Exploratory host work only. No extra
verified lessons, fitting, P0 edits, reserved tests, threshold search,
production integration or deployment. Keep all grades including failures.

## Motivation from exposed data

[P0](../RESULTS.md) withheld 402 of 1,536 revisions. On those exposed
records we subtracted the focused clock preference after exchanging
the two printed times from the original preference. The sign predicted
the current position in all 512 base/swap pairs, including the fourteen
single-reading errors. The smallest absolute half-difference was about
0.63 natural log units. This informed the 0.5 cutoff below. Those old
results are development diagnostics only. Agreement can still be wrong
when the model consistently misunderstands an operator.

## Fixed decision

1. Retain P0's 128 verified lessons and document checks. Admit eight more
   two-time constructions with exactly one requested revision and only
   literal distractors. [The runtime](recover.py) knows the syntax
   boundary, never the direction tags in the generator. Keep direct
   decisions, unknowns, conflicts and unsupported-document refusals.
2. Run the frozen P0 router on the supported case. Honor explicit
   deferrals and contradictory verified slots on an identical structural
   signature. Keep existing time decisions unless vetoed by that feedback.
   Only `insufficient experience` from retrieval and `actions disagree`
   are eligible for recovery. An absent model or cold bank cannot qualify.
3. For a focused sentence with times A then B, define `m` as the sum of
   the four log probabilities of A (including stop) minus that of B.
   Exchange the values within this sentence alone. Define `m'` as the
   score of B minus A on this second request. The statistic is
   **(m + m') / 2**, positive for the first mention, negative for the
   second. Any fixed preference for one particular clock cancels. Require
   absolute magnitude at least 0.5. Relative comparisons such as “earlier
   of” are outside this contract: the correct slot must be value-independent.
4. Before a deferred case gets another reading, check the wording using
   seven fixed, independent-of-test ID and time substitutions. Four have
   the same hour, three have different hours. Cache both orders of each
   probe; neither order carries a reference answer. Require at least six
   of seven comparisons above threshold pointing to the same position.
   Exclude a probe with the actual bus or actual unordered time pair. A
   matching verified role can veto an opposing prediction. Finally require
   the real pair's statistic to agree. Return only its own original clock.
   These votes measure stability, not independent evidence of correctness.

## Fresh panels and controls

Python Random 210973. Exclude the IDs and clocks of both historical
access panels, all P0 panels and all probes. [Generate](panels.py) three
disjoint panels: eight familiar phrases from P0 feedback, the eight P0
rewrites absent from feedback, and eight additional phrases absent from
P0. P0's original syntax rejects the last group. Also run the unmodified
P0 scoring policy with identical syntax access to isolate the contribution
of recovery. No runtime receives a test label, paired row, block, variant,
or family. The same author designed the templates and this procedure.

Each panel has 24 numerical blocks with four pairs of opposite-direction
constructions. Balance same versus different hours and target first versus
second. Each phrase appears in a triple: base, reverse the clocks, change
only the distractor. Score all 576 cases. Also require both right in each
of 192 swapped pairs, 192 stable pairs and 96 original direction reversals.
Keep any withholding in all strict denominators. Separately require all
1,152 structural controls across panels to return their exact expected
outcome, with no model or probe call. Include contradictory, conditional,
relative, invalid and repeated notices.

[Compare](evaluate.py) original and shared-syntax P0, full and focused
restricted scoring, filling eligible deferrals from the focused winner,
requiring both focused readings to pick the same slot, the thresholded
paired statistic alone, the probe vote alone, the paired statistic with
probe confirmation without P0, P0 with the paired statistic alone, and
the complete policy. Count wrong, right, withheld, transitions, extra
readings and per-family outcomes. For differences in swap accuracy against
shared-syntax P0 and focus, use 10,000 paired bootstrap samples of whole
blocks (Random 611354, six draws with replacement in each residue modulo
four, ordered draws 250 and 9,750). These intervals describe variation in
numbers and order within the fixed phrases only.

## Collection, audit and decision

Use the parent's pinned LFM2.5-350M BF16 MPS model and runtime. Verify
the model's 148 parameter hashes before and after each job. Measure each
case independently in live request shapes: prompt alone for its activation
and one unpadded batch per view (three full candidates, two focused, two
exchanged). Recompute the exchanged reading from the original input even
if another sample contains the same text. Collect all readings for equal
comparisons; a live recovery only needs the exchanged pair after the
checks. Calibrate seven pairs in two orders with two candidates each for
24 forms: 672 continuations once.

Audit the first two blocks per panel plus all probes using literal chat
prefixes, the explicit head and cross entropy at identical candidate batch
sizes. Require all 6,720 token log scores within 0.0001, exact activation
masks, preferences, probe votes and policy decisions. This checks fixed
shapes; it makes no claim across batch sizes.

Require zero wrong answers, ≥95% coverage, ≥80% correct per phrase pair
family, ≥95% strict accuracy in each pair category and no previously correct
shared-syntax P0 answers lost, in **every** panel. Also require structural
and numerical checks and a positive lower bound for the swap gain over
shared-syntax P0 on the rewrite panel. Count benefits over the focused
control separately. Stop at this comparison regardless of the outcome.
