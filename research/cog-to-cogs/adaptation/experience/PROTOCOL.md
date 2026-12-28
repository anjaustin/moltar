# P0: can a frozen model learn from externally verified decisions?

This is a new exploratory host test. Before inference, lock this plan, the
[engine](engine.py), design, all prompts, candidate lists, grades, sampler,
evaluation code, numerical check and inherited hashes in `freeze.jsonl`.
Keep every outcome. No fitting weights, threshold selection, access to
earlier reserved partitions, device work or changes to ordinary chat.

**Question.** Given a rescheduling notice, which of two printed times is
current? A local co-occurrence check can find both. Can feedback on other
notices teach the system when to follow the full schedule, focus on a
single sentence, take a particular mention, or withhold? Does a signature
from inside the model add anything to local word patterns?

## Boundaries and data

The runtime recognizes a closed syntax of ordinary `Bus … leaves at …`
reports and sixteen forms of a two-time revision. It knows the valid forms,
including the test wording, but receives no direction labels at inference.
The signed answer key lives in the generator. An evaluator-only handwritten
direction reader with all phrases is the explicit deterministic control.
This is a controlled test of transferring feedback, not open-language
comprehension. Both the design and the fixtures have the same author.

[Generator](design.py), Python Random 628454. Exclude all times and route
IDs in the two access panels. Draw 80 disjoint numerical blocks of three
four-digit IDs and four clocks each. Half the blocks use the same hour,
half use four different hours. Alternate the target sentence's position
every two blocks. Use the same two times across four pairs of phrases
per block. Each pair reverses which mention is current. Every revision
has one unrelated, differently timed service in a separate sentence.

* Feedback only: first 16 blocks × 8 phrases, 128 verified current times.
  Take one example per wording per block. No correctness selection.
* Familiar: 32 new blocks, same phrases. Rewrite: 32 more new blocks,
  eight phrases absent from feedback. These include rescheduling,
  originally/currently, negation and replacement. No teaching on either.
* Each test block has eight triples: original, swap the two clocks, and
  keep the original revision but change just the distractor. Score all
  768 requests per panel, preserving every abstention as a strict miss.
  Require both answers on each of 256 swapped and 256 stable pairs.
  Separately hold all clocks fixed and reverse the linguistic roles
  between the two original phrases in each family (128 pairs).
* 448 separate checks on the 64 test blocks must bypass both memory
  search and model inference. In each block: literal, repeat, absent,
  conflicting literals, mixed update, unsupported possibility, and absent
  query in an incomplete document. Require TIME, TIME, UNKNOWN, CONFLICT
  and three ABSTAINs respectively. None can inflate revision accuracy.

## Measurements and feedback

Use the [pinned environment](../requirements.txt), [files](../checkpoint.sha256)
and 148 BF16 parameter hashes of LFM2.5-350M, M4 MPS, eager attention,
no gradients. [Measure](liquid.py) once in unpadded batches of up to 32
at equal length. No sampling or free replies. Score each distinct printed
clock in the whole notice (three) and in the target sentence (two) as
the sum of four log probabilities including EOS. Use the same current-time
question, no menu, one user turn. Equal maxima give no preference.

Separately run the target-only prompt without any answer tokens. Subtract
its last-layer state just before the first clock from the one just before
the second, taking the last non-space token in each prefix. Pack a positive
and negative bit plane (256 bytes total) with a dead zone of half the RMS
of that difference. Extract three positional 256-bit character 3/4-gram
presence fields from the text left of, between and right of the clocks,
after removing the route label. Keep the planes and fields distinct.

Each verified experience retains these two signatures, hashes of the
request and unordered clock pair, two winning local slots and the
confirmed slot. No literal answer retrieval. For each new case:

1. Use the mean of the two Dice similarities on active bits. A one-channel
   control uses its single similarity. Exclude the query's unordered
   clock pair. Require similarity ≥0.50. Keep at most one nearest
   experience per distinct pair, ties by ascending request digest.
2. Take the nearest seven. For each action, count how often it matched
   the verified slot in these seven cases. The five actions are ranking
   the two eligible times with full evidence, ranking them on the target
   alone, taking the first mention, taking the second, or declining.
   The interface permits explicit verified deferrals; these teaching
   examples all have answers.
3. Require all seven neighbors and at least six successes for the best
   applicable action. Withhold if tied winners disagree on this input.
   Attribute agreeing ties to the first in the above order. Counts are
   empirical votes, not calibrated probabilities.

## Controls, audit and stopping

[Grade](grade_memory.py) the complete printed set, restricted full and
focused scores, their agreement, first, second, empty memory, position
decisions using text alone or activation alone, all actions with text-only
retrieval (`no-state`), shuffled feedback (Random 119539), full policy,
and the explicit phrase reader. Compare strict swap accuracy to full,
focus, no-state, text-only and shuffled. Preserve the correct/incorrect/
withheld transitions. For each difference use 10,000 paired block bootstrap
draws, sampling eight blocks with replacement per block-index residue
modulo four, Random 842261, ordered positions 250 and 9,750. These
intervals cover numerical variation within this fixed grammar only.

The first two blocks of each split get a second measurement (112 requests,
560 continuations) with a literal chat prefix, explicit output head and
cross entropy. Check token log discrepancies, independently indexed states
from the causal prefix with both continuations present, slot preferences,
and decisions with the original memory. Require identical bit masks,
preferences and delivered answers and maximum absolute log difference
≤0.0001 for numerical acceptance. Never replace primary records.

For an exploratory pass require the structural and numerical checks,
zero delivered errors, ≥80% coverage, and positive lower bounds for swap
gains over **each** of restricted full, focused and shuffled on **both**
panels. Claim an activation contribution only with positive lower bounds
over `no-state` on both. All controls, including the parser, remain visible.
Stop after the two panels regardless of outcome. No production promotion.
