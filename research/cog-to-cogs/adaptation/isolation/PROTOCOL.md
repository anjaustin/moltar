# Can a targeted edit preserve other skills?

This is a fresh exploratory follow-up to [P2](../guided/README.md).
Keep that stop decision and all prior grades. No P1 reserve, production
checkpoint, deployment or confirmatory claim. Lock this file, generator,
evaluation variants and dependencies before screening. Lock the selected
prompts and maps before optimization. No evaluation result can select an
arm, site, task, rank, norm or stopping time.

## Two directions, one primary test

The primary edit trains on **revised assignments** (`bind`) while protecting
**addition** (`sum`) and literal **copying**. P2's supervised edit helped
assignments and hurt sums, and its trained edits hurt copying. Reverse
the two skills in a second, descriptive experiment. Hold out two-number
comparison as an additional monitor never used in any protection mechanism.
Use new generator keys disjoint across pairs, splits and earlier P2 tasks.
Assignment numbers exceed the P1 range. All replies must be a single
decimal integer through EOS, allowing surrounding whitespace. Half the
pairs per task change the answer when a single number changes.

* Separately screen four wordings per skill on the same 32 **screen**
  prompts each. Choose the wording closest to 60% frozen greedy accuracy
  to leave room for improvement. Break ties by more mixed four-draw
  rewards, then lower index. The runner-up is the paraphrase. Four
  full-vocabulary draws at temperature 1, two positions including EOS,
  seed 4001 reset per wording. No per-item filtering. The paraphrase
  appeared in screening only, with other problem keys.
* **Profile** 48 new prompts per skill and 32 copies. **Optimize** each
  skill on its own 64 new prompts. Use the winning wording for both.
* **Evaluate** 48 fresh questions per skill on each of the training
  wording and paraphrase, 48 copies (half also contain an irrelevant
  addition), and 48 comparisons with balanced winning positions. For
  the latter, the compared numbers straddle a threshold in changing
  pairs; the identifier changes in stable pairs. No use of comparison
  prompts to train, profile or fit a router. All examples are synthetic.

## Static weight isolation

Use the [P2 model and implementation](../guided/PROTOCOL.md) unchanged:
LFM2.5-350M BF16 on M4, rank-four orthonormal SVD frames in attention
value and output linears on blocks 2 and 14, one 16-vector per policy,
64 active core entries. At zero edit compute each profile prompt's
gradient of log probability of its reference integer and EOS. Within a
task, let `F` be the mean outer product of these gradients. This
supervised sensitivity estimate is a local approximation.

1. `direct`: take the top 16 eigenvectors of the target `F`.
2. `protected`: remove the span of the **top eight directions per
   protected family**, orthonormalizing their union with QR. Within
   the remaining 48 dimensions choose the 16 leading eigenvectors
   of the target `F` restricted to that space.
3. `sham`: remove 16 random orthonormal directions instead, then repeat
   the same restricted target calculation. This controls for reducing
   the candidate dimension.
4. `random`: take a separate 16-dimensional random orthonormal map.

Use FP64 spectral analysis and FP32 maps, require orthogonality and
full column rank, and measure the physical combined update. Record
captured fractions of squared reference gradient on each profile task.
Random maps use CPU Gaussian QR with seed `s` for random or `s + 1000`
for sham. Fit all four in parallel using [the P2 optimizer](../guided/trial.py):
seeds 211, 223, 227, 229, 233, the same draws and ordering within seed,
four draws per prompt, 16 batches of four, leave-one-out REINFORCE,
momentum 0.8, final norm 0.6. Use the last iterate. No gradients from
the protected tasks participate in the reward updates. Profile all
families once for the experiment; report this overhead separately.

## Conditional activation

As a separate control for practical isolation, switch on the trained
`direct` edit only for prompts identified as its skill. Fit the fixed
bag-of-words rule in [design.py](design.py) using only labeled **profile**
prompts. Count lower-case alphabetic words, `+` and `=`, omitting
numbers. Normalize each prompt vector, then normalize the sum per
family. Accept the top skill if cosine is at least 0.65 and beats the
runner-up by at least 0.10. Otherwise use frozen, including when copy
wins. Lock the rule before screening. The route depends on text alone,
before generation. Record routing errors and coverage including on the
unseen monitor. Report both single-skill switches and an additional
two-adapter switch (32 total coefficients). Also apply the single-skill
switch to `protected` as a secondary comparison. Replay by selecting the
complete saved response under identical per-prompt randomness; check
against live per-example switching on the first seed. Routing requires
an inference-time decision, and has a separate cost and failure mode.

## Readout and decision

Use the same four-policy batch shape for all scores. Decode greedily
and with the P2 recommended settings (temperature 0.1, top-k 50,
penalty 1.05), two streams seeded 2141 and 6317, eight positions
including EOS. Use mean pass@1, never best-of-two. Score both answers
in each pair, including changed-target pairs separately. Record
truncation, invalid completions, repetitions, gains and losses. Treat
the same 288 evaluation prompts as repeated measures.

The primary isolation outcome is the reduction in **new errors** from
`direct` to `protected` on the other skill and copying. A new error is
an answer correct under the matching frozen decode that now fails.
Divide by all prompts in that family. Average the two family rates
equally. Keep target gain and the unprofiled monitor separate. Take
the median of paired seed differences. Compute paired 95% percentile
intervals using 10,000 draws (seed 8999), resampling training seeds
and whole pairs within family, wording and answer-change strata.
Keep streams paired. All other contrasts are descriptive.

Count a policy as a promising **useful edit** in a direction only if:

* Sampled target gain over frozen across both wordings is at least
  3 percentage points, with a positive lower bound, positive greedy
  median, positive paraphrase median and a positive median gain on
  both-correct changed-target pairs.
* On **each** other family, including comparison, median sampled
  new errors are at most 2 points and median greedy net loss is at
  most 2 points. Report individual seeds even if medians pass.

For **static isolation** also require a positive lower bound on the
primary reduction, positive median reduction versus sham and at most
2 points of median target loss versus direct. Apply the useful-edit
checks separately to the switch; no claim about static isolation can
be based on switching. A policy that keeps behavior unchanged earns
no target gain. Stop here irrespective of the result. Preserve logs
and hashes, discard temporary weights. No broad safety inference.
