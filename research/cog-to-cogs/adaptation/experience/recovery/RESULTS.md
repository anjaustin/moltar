# P1: where an extra reading helped and where it failed

[Overview](README.md) · [First plan](PLAN.md) · [First grade](results.jsonl) ·
[Reproduce](REPRODUCE.md) · [Follow-up plan](VALIDATION.md)

## Development evidence

[P0](../RESULTS.md) withheld 14 familiar requests and 388 rewrites.
Filling those 402 gaps with the focused model's top choice would give
388 correct and 14 wrong. The [development replay](development.py)
found a focused reading of each exchanged sentence in the old archive.
Comparing the two readings recovered all 402. These results informed
the method and cutoff. The final 140-lesson policy also answered all
1,536 exposed revisions and passed the original 448 structural controls
in replay. The P0 grades remain unchanged.

## First locked test: failed

The [manifest](freeze.jsonl) fixes the 128 verified lessons, the
comparison procedure, three fresh panels and their answer keys. The
first two reuse forms from P0. The third adds eight forms absent from P0.
The test used **1,728** distinct two-sentence notices and **1,152**
separate controls. No extra feedback was allowed. Each panel contains
24 independent sets of numbers. Within one set, several wordings,
directions, swaps and distractor changes reuse the same clocks.

| Method | Right | Wrong | Withheld | Swap /576 | Stable /576 | Direction /288 |
|---|---:|---:|---:|---:|---:|---:|
| Original P0 | 842 | 0 | 886 | 273 | 281 | 137 |
| P0 with all 24 forms admitted | 985 | 0 | 743 | 321 | 328 | 161 |
| Full notice, local choices | 1,554 | 174 | 0 | 480 | 517 | 239 |
| Focused sentence | 1,627 | 101 | 0 | 533 | 542 | 255 |
| P0, fill gaps with focused answer | 1,627 | 101 | 0 | 533 | 542 | 255 |
| Both readings prefer the same position | 1,599 | 72 | 57 | 533 | 533 | 247 |
| Compare scores across both orders | 1,644 | 78 | 6 | 548 | 548 | 260 |
| Use only the seven substitution votes | 1,656 | 72 | 0 | 552 | 552 | 264 |
| Score comparison plus probe confirmation | 1,644 | 72 | 12 | 548 | 548 | 260 |
| P0 plus score comparison | 1,644 | 78 | 6 | 548 | 548 | 260 |
| **Locked P1: P0 plus confirmed comparison** | **1,644** | **72** | **12** | **548** | **548** | **260** |

Every pair requires two correct answers. **Swap** exchanges the times
in the target sentence, **stable** changes only an unrelated time, and
**direction** reverses the active role while leaving both times in place.
Withholding counts as a miss. Original P0 refuses all eight additional
forms at the syntax boundary. All other comparisons use the same forms.

| Wording | Shared-syntax P0 right | P1 right | Wrong | Withheld | Swap /192 | Stable /192 | Direction /96 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Familiar | 560 | 576 | 0 | 0 | 192 | 192 | 96 |
| Earlier rewrite | 282 | 567 | 0 | 9 | 189 | 189 | 93 |
| Additional | 143 | 501 | 72 | 3 | 167 | 167 | 71 |

P1 preserved all 985 correct decisions from the shared-syntax baseline.
Of the 743 remaining requests, it recovered 659, answered 72 incorrectly
and withheld 12. In the first two panels alone it recovered **301/310**
without a wrong answer. The primary did not pass the third panel.

| Swap accuracy difference, percentage points | vs shared-syntax P0 | vs focus |
|---|---:|---:|
| Familiar | +6.25 [1.04, 13.02] | +0.52 [0.00, 1.56] |
| Earlier rewrite | +50.00 [47.92, 52.08] | +3.65 [1.56, 5.73] |
| Additional | +61.98 [60.94, 62.50] | +3.65 [1.56, 5.73] |

The paired 95% intervals resample whole numerical blocks within each
hour/order stratum, using 10,000 draws. They describe these fixed
phrases. A positive gain can coexist with an unacceptable error rate.

### Three decisions that explain the counts

* **A clock preference.** In [row 91](records/signals.jsonl#L93),
  bus 2448 “will now leave at 06:11 but was due at 06:22.” The focused
  score for the first clock minus the second was −0.127. Swapping the
  values made the first-position advantage +8.997. In both presentations
  the model picked `06:22`. Averaging the two positional margins gave
  +4.435, favoring the first mention. All seven substitutions agreed.
  P1 returned `06:11`. The actual comparison requires only the current
  sentence; another dataset row is never an input.
* **An appropriate refusal.** In [row 597](records/signals.jsonl#L599),
  bus 8282 “had 10:40 replaced by 12:40.” Both orders favored the first
  position, with average margin +4.376. Six substitutions favored the
  second. P1 withheld. Probe confirmation prevented six errors overall,
  including three versions of this request. Six other requests fell
  below the 0.5 margin threshold. All twelve remaining refusals came
  from four triples about replacements. On ten of those twelve the
  single focused reading would have been wrong.
* **A shared misunderstanding.** In [row 1164](records/signals.jsonl#L1166),
  bus 7579 “departs at 01:15 and no longer leaves at 22:48.”
  The two readings and all seven substitutions supported the second
  clock. It was precisely the one withdrawn. P1 gave the obsolete time
  on **all 72** instances of that phrase, including three where a
  single focused reading had been right. Agreement measures consistency.
  It cannot verify the meaning of the sentence.

The [controls](panels.py) returned 144 correct literal times, 72
`UNKNOWN`, 72 `CONFLICT` and 864 `ABSTAIN`, without inference. The
[primary archive](records/records.sha256) contains 1,728 signatures and
12,096 candidate continuations plus 672 calibration continuations.
The live P1 fallback would need 743 additional two-candidate readings.
The collection measured every alternative for comparison.

### Numerical check: failed

All 6,720 token scores in the audit matched exactly, including the
probes. Model preferences, probe votes and returned choices also matched.
But **114/144** activation signatures differed. The primary computed
each signature from one bare prefix. The audit took the same positions
from a batch of two sequences containing candidate suffixes.

The [shape diagnostic](shapes.py) reran all 144 cases with five input
shapes. Its [measurements](shapes.jsonl) preserve both original results.

| Inputs compared at the same pre-clock positions | Different signatures /144 |
|---|---:|
| Original primary vs repeated single prefix | 0 |
| Original audit vs repeated two candidates | 0 |
| Single prefix vs two identical prefixes | 114 |
| Single prefix vs single sequence with suffix | 78 |
| Single sequence with suffix vs two copies | 36 |
| Two prefixes vs two copies with suffix | 0 |
| Two identical suffixes vs two different suffixes | 0 |

Changing batch size alone reproduced the discrepancy. Sequence length
also mattered with batch size one. Among mismatches, 9–36 bits of
2,048 changed. The list of retrieved neighbors changed in 67 cases,
including 38 with different members. None changed the chosen answer on
the audited cases. Use exactly one bare prefix for the signature. These
checks cover this BF16 MPS runtime and these shapes only.

## Repairs on exposed data

The [withdrawal rule](withdrawal.py) selected the clock outside the
“no longer” predicate on four permitted forms. [Replaying](checked.jsonl)
left **1,716 right, 0 wrong, 12 withheld**. The rule corrected all 72
failures while bypassing the model for 288 revisions.

Next, [the verified-role lookup](verified.py) required six distinct
other clock pairs with unanimous verified feedback on the exact positional
signature. A conflicting lesson or explicit deferral vetoes delivery.
With the original 128 lessons, the count stayed at 1,716. Twelve more
[teaching events](reviews.py) covered two replacement forms. These use
synthetic before/after timetable entries disjoint from the test.
The [retrospective comparison](retrospective.jsonl) then reached
**1,728/1,728**. Of these, 720 used a verified role, 288 the withdrawal
rule, 425 the existing model router and 295 the confirmed comparison.

These numbers describe a repair designed after seeing the failure.
An even simpler control, withdrawal handling plus precomputed substitution
votes, also scored 1,728/1,728. Reusing the same decision for one
wording works whenever the correct role is constant. This comparison
cannot establish a need for retrieval or per-request inference.

## Separately locked follow-up: passed within the supported grammar

The [new plan](VALIDATION.md) and [manifest](validation.jsonl) fixed
the runtime, twelve added lessons and a fresh numerical test. Each of
16 blocks exercised the same 24 phrases in both orders. Times were
one minute apart or differed by exactly one hour. Each target appeared
alone or among two reports about other buses, one sharing a target time.
The cases are correlated within blocks and repeat the same phrasing
across blocks. All labels come from synthetic schedule changes.

| Method | Right | Wrong | Withheld | Both orders right /384 |
|---|---:|---:|---:|---:|
| P0 policy with all forms admitted | 402 | 0 | 366 | 181 |
| Focused reading | 692 | 76 | 0 | 333 |
| Original P1 | 703 | 28 | 37 | 351 |
| Add withdrawal handling | 739 | 0 | 29 | 369 |
| Also use exact verified roles, 128 lessons | 739 | 0 | 29 | 369 |
| **Revised, 140 lessons** | **767** | **0** | **1** | **383** |
| Withdrawal rule plus cached substitution votes only | 768 | 0 | 0 | 384 |

The [fresh grade](validation/results.jsonl) meets the follow-up targets.
The final policy kept all 402 correct P0 decisions and recovered 365 of
366 refusals. It got 256/256 familiar, 256/256 earlier rewrite and
255/256 additional requests right. The twelve extra examples recovered
14 instances each of “had A replaced by B” and “has replaced A with B.”
All 28 had times with the same minutes and different hours. They are
fourteen **pairs**, not 28 independent observations.

Of the 768 decisions, 320 used verified roles and 128 used the withdrawal
rule. These **448** needed no live inference. The remaining 320 used
Liquid: 94 full-notice and 76 focused decisions, then 149 answered and
one withheld after the extra reading. The [collection](validation/records.sha256)
also measured both readings for the bypassed cases to support the controls.

The sole refusal, [row 418](validation/requests.jsonl#L420), was
“Bus 104 has shifted from 18:24 to 19:24.” A single reading picked the
old time. The two positional margins (+4.274 and −4.152) nearly canceled,
leaving +0.061, below the 0.5 requirement. All seven probes preferred the
second position. The engine kept the original cutoff and withheld.
[Row 414](validation/requests.jsonl#L416) uses the same bus and clocks
but says “had 18:24 replaced by 19:24.” Six verified examples of this
wording justified `19:24` directly. The refusal illustrates the boundary
between a known form with verified examples and one with only model votes.

All **192** structural controls passed without inference: 16 literal,
16 unknown, 16 conflicting and 144 unsupported or ambiguous. The
[independent repeat](validation/repeat.jsonl) matched all 5,184 token
scores, 192 one-prefix signatures, preferences and decisions. Signatures
taken from the longer candidate batch still differed on 173/192. The
original failure stands; the revised measurement holds shape fixed.

**Interpretation.** On the tested templates, the role of a time depends
on the surrounding phrase and never on the clock values. A table of
substitution votes with the withdrawal rule solved the same fresh test
without a model call per question or the twelve added lessons. It is
a useful benchmark for a fixed vocabulary. The earlier unanimous
withdrawal error explains why model agreement alone is insufficient
to validate another form. These experiments demonstrate a local repair
on a controlled task. They leave open how often unfamiliar real notices
are recognized and whether the method transfers to other tasks.
