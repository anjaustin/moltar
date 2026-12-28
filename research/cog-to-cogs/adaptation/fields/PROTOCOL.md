# Can a small edit help a transit assistant without breaking its other jobs?

Exploratory, with **departure extraction** primary. Intent and JSON are
parallel secondary targets. Keep every earlier decision, grade and reserve
unchanged. Use only newly generated examples; no screening or selection by
model results. Freeze this plan, generator, graders, rules, inherited source
hashes and all questions before any task runs. No deployment or merge.

## Inputs and scores

[Generator](panel.py), RNG seed 206477. For each target use 20 profile
pairs and 32 different training pairs, one wording. Test fresh pairs in
both that wording and a held-out rewrite of the same underlying problem.
Randomize member order together across wordings. Keys are distinct by
pair, including across partitions; numbers and vocabulary may recur.

* **Extraction, 60 test pairs.** Three times per prompt. Change one time,
  rotate the reports, remove the bus, introduce conflicting times, switch
  absence to conflict, or leave ownership ambiguous between two buses.
  Require HH:MM, `UNKNOWN` for missing or ambiguous and `CONFLICT` for
  inconsistent reports. Separate supported accuracy from each refusal
  type; count unsupported clock times.
* **Intent, 24 pairs.** `TIME`, `FARE`, `STOP`, or `OTHER`. Change the goal,
  swap a wanted and an ignored request, or reverse the clauses without
  changing the goal. Rotate the menu. Report label counts including OTHER
  and the effect of negated distractors. Rewrite both wrapper and requests.
* **Structured output, 24 pairs.** Two gate assignments. Change a gate,
  reverse order, remove a route or contradict an assignment. Require
  exactly `route` (integer) and `gate` (integer or null) in one JSON
  object. Require null on absent or disputed gates. Report valid schema,
  field correctness and whole-record correctness separately. Duplicate
  keys, booleans, strings for integers, or extra material fail.
* **Comparison, 16 pairs**, one wording. Reverse the requested comparison
  or the order of the numbers. No use in training, protection or routing
  calibration. Both other targets also serve as monitors for each edit.

All 464 test prompts require complete, exact answers through stop within
24 tokens; ignore outer whitespace and JSON key order. Count a pair only
if both answers pass, separately for changed golds and order invariance.
Keep malformed and truncated output in denominators. Use [text-only
controls](controls.py): first and last value (intent cue within the
request; JSON copies query ID), and a literal parser written for the two
grammars, including a closed phrase book. These controls know the formats.
Separately simulate a verifier that accepts a generator answer only when
it agrees with the parser, otherwise deferring. Report coverage; no credit
for deferral. Do not equate this with running the production reader.

## Fitting and generation

Use the [same pinned M4 BF16 model and rank-four frames](../isolation/PROTOCOL.md),
blocks 2 and 14, value and output projections. Change the objective to
supervised mean log probability **per token of the whole reference plus
EOS**, averaged over prompts. This gives multi-token labels and JSON a
learning signal even if every free-form reply fails. Canonical compact
route-first JSON for learning only. No teacher forcing at evaluation.

1. At zero edit compute 40 independent reference gradients per task in
   the 64 active coordinates. Build the same FP64 second-moment projections
   as before. Direct uses the top 16 target directions. Protected first
   removes the top eight directions of each other target jointly. Sham
   excludes a random 16-dimensional span (seed + 1000) and random uses a
   Gaussian QR basis (seed). Record projected energy, orthogonality and
   hashes. Freeze maps before fitting.
2. Per task and seed 307, 311, 313, 317, 331, shuffle its 64 rows once
   (Python Random). Train all four arms in parallel from 16 shared zero
   FP32 coefficients each, on the same 16 batches of four. Momentum =
   0.8 times previous momentum plus unit objective gradient. Set the vector
   to unit momentum times 0.6 times fraction of steps completed. Use only
   the last iterate; verify actual update norm 0.6 within 0.00001.
3. One user turn, cached decoding, greedy and two sampled streams
   (7151, 9341; temperature 0.1, top 50 including ties, repetition penalty
   1.05). Pair randomness across arms, seeds and frozen via one uniform per
   prompt and step per stream, inverse CDF in token ID order. Mean sampled
   pass@1. Use identical four-policy batch shapes and require matching
   unedited and zero-edit token sequences. Check base parameter hashes.
4. Secondary, per protected fit: predict benefit on its own 40 profile
   prompts by net greedy repairs minus losses within each text bucket.
   Buckets use mention counts or ambiguous ownership, or plain vs position
   of negation. Switch on only for the matching prompt contract with
   strictly positive net repairs. Otherwise keep frozen. Compare to
   switching on for every matching contract. Replay whole replies offline,
   check live greedy and sampled switching for seed 307. This tests a
   simple rule in a known interface. Profile scores are in-sample for map
   design. Report coverage, repairs and reversals on test.

Separately measure the original frozen **LFM2-350M Q4_0** on the Moto if
available, same user text, greedy, same cap, fresh context per example.
Report timing and memory. No adapters, retrieval or device changes. The
two checkpoints, runtimes and hardware differ; no causal comparison.

## Decision and stop

For each arm require median sampled target improvement over frozen ≥3
percentage points across wordings, paired 95% lower bound above zero,
positive greedy, rewritten sampled and changed-pair sampled median gains.
Also require median sampled gain ≥−2 points separately on supported and
unresolved inputs (intent: named vs OTHER). On **each** other task require
median new sampled errors ≤2 points of all trials and median net greedy
change ≥−2 points. Count a new error when a matched frozen success fails.
Apply these usefulness checks separately to both switches.

The primary isolation contrast is direct minus protected sampled new
errors averaged equally over the other two profiled tasks for extraction.
For static isolation require a useful protected edit, positive lower
bound for this reduction, positive median reduction versus sham and
median target change versus direct ≥−2 points. Repeat descriptively for
the other targets. Report the random control, seed variation and failures.
Use medians of paired seed contrasts in points. Percentile intervals:
10,000 draws, RNG 38873, resample five training seeds and whole problem
pairs within task and pair kind with replacement, retaining both wordings,
members and streams jointly. No multiplicity adjustment; descriptive
intervals on synthetic cases. Stop after this run regardless of outcome.
Archive observations and hashes, discard disposable weights.
