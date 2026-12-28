# Why did the transit assistant fail?

[Design](PROTOCOL.md) · [Results by condition and seed](RESULTS.md) ·
[Reproduce](REPRODUCE.md) · [Evidence](records/records.sha256)

**The model can copy a time. It struggles when it has to choose the
right line, decide whether the evidence is sufficient and write the
answer in a prescribed form.** These problems interact. The
[earlier experiment](../fields/README.md) asked for all three at once.

We separated those demands on the same 96 answerable questions with
the frozen LFM2.5-350M BF16 model on the M4. Each cell counts exact,
complete greedy replies.

| Information shown | Ask for HH:MM | Also explain when to say UNKNOWN or CONFLICT |
|---|---:|---:|
| Three bus notices | 3/96 | 0/96 |
| Only the correct notice | 92/96 | 14/96 |

The lower row gives away which notice to read. Its 92 successes show
that copying is usually possible **after someone else has done the
lookup**. With three notices, removing the two fallback clauses gained
3.125 percentage points (paired 95% interval 0 to 6.25). It also
produced 29 unsupported clock times on 144 missing, ambiguous or
contradictory cases. Dropping the clauses alone is a poor fix.

## One question, four answers

> Bus 643 leaves at 08:10. Bus 715 leaves at 13:14. Bus 490 leaves at
> 16:46. When does bus 643 leave?

With all three notices and both fallback instructions, the answer was
`CONFLICT`. Asking simply for HH:MM yielded `08:30`, a time absent
from the notices. With only the first sentence and the question, the
fallback instructions still produced `CONFLICT`. The simpler request
then got `08:10`. This is row 0 in the four departure conditions.

Three observations help explain the pattern:

* **The fallback dominates immediately.** All 96 full replies were
  `CONFLICT`, even though every bus had exactly one departure. The median
  probability of the first token `CON` was 95.1%. Reversing the two rules
  gave 72 `CONFLICT` and 24 `UNKNOWN` answers. The original rule got 46/48
  actual conflicts right, but zero of 96 missing or ambiguous cases.
* **The format can become the answer.** Without either rule, the model
  printed the literal text `HH:MM` on 47/48 rewrites with three notices.
  On the other wording it often stopped after two digits. Every full and
  plain departure reply stopped within budget. A longer cap would leave
  those answers unchanged.
* **Some information about the right line survives.** On the original
  prompts, we scored the likelihood of writing each listed time through
  the stop token. The correct time ranked first among the three on 58/96
  questions. Including the two fallback choices made `CONFLICT` win all
  96. This diagnostic supplies complete candidate strings. It earns no
  generation credit.

For a harder check we changed which bus was requested, or kept the
question fixed and swapped two bus numbers on the timetable. In 44/48
pairs the relative scores moved toward the correct time on average.
Only 14/48 pairs ranked the correct time first **on both sides**, even
when restricted to the three times. A score can move toward the truth
without changing the answer. On rewrites of the plain request, the last
listed time won 42/48 such rankings although it was correct only 16 times.

Wording A names the bus before the time. Wording B puts the time first
and rephrases the question and rules. These changes travel together in
the main comparison, so the rewrite gap alone cannot tell us which
specific words caused it. Swapping only the question and its rules
between the two formats still gave zero correct full departures.

## Why did JSON fail?

Given the same two notices, the model could return the requested route
alone 96/96 times and its gate alone 79/96 times. The original two-field
JSON request got **0/96**. Returning the gate alone passed both sides of
31/48 pairs, including 15/24 pairs where route numbers traded places.

For example, route 944 first used gate 16, then gate 76 after a swap.
Asked for the gate alone, the model gave `16` and `76`. Asked for JSON,
it printed only the two key names both times. Given a worked example
about route 12 and gate 6, it returned `{"route": 12, "gate": 6}` both
times. These are rows 48 and 49.

* With that example, **all 82 schema-valid records copied route 12**.
  Seventy-two also copied gate 6. Neither value was a correct answer.
* Starting the reply with `{"route":` yielded 48 valid records, all
  reporting route `1`. Supplying the requested ID and both keys yielded
  14 correct records, 61 valid null gates, one other valid error and
  20 replies that continued into a second object.
* Forcing a choice between the two complete candidate records with the
  route supplied gave 72/96 correct rankings. Allowing a null gate reduced
  that to 33/96. Wording mattered: on the rewrite, null won all 48.
* Shorter context was no universal remedy. With only the relevant gate
  line, correct bare gate answers fell from 79 to 51. On 45 rewrites the
  entire answer was `A`.

We also tried the example system message from the
[model card](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/README.md#chat-template).
It produced 4/96 correct JSON objects and 0/96 correct departures on the
original full requests.

## Intent depends on the menu

Plain requests scored 66/96. Adding an instruction to ignore a second
goal scored 53/96 with that clause first and 56/96 with it last. In the
latter condition the model returned the ignored label 15 times, an
unrelated label 23 times and an invalid label twice. It answered `FARE`
only twice across 24 fare requests.

Rotating the four label definitions by two positions, leaving the request
and correct label unchanged, **changed 62/96 replies**. It fixed 19 errors
and broke 26 successes. The output is highly sensitive to how the choices
are presented. Misreading the word “ignore” explains only part of the
failure.

## Did a smaller edit help?

We replayed the original extraction fits and compared each edit with
zero in the same batch. Counts are medians across five training seeds.
Every column here has 96 supported questions.

| Extraction edit | Full timetable request | Plain timetable request | Intent, ignored clause last |
|---|---:|---:|---:|
| Zero | 0 | 3 | 56 |
| Quarter direct (norm 0.15) | 0 | 6 | 51 |
| Full direct (0.6) | 15 | 26 | 39 |
| Protected (0.6) | 0 | 5 | 57 |

Scaling down the same fitted coefficients still cost intent accuracy.
The full edit recovered 70/240 familiar full requests and 131/240
familiar plain ones across the five fits. **It recovered zero of 240
rewrites in each condition.** Protection preserved more intent answers,
with no full timetable recoveries. Scaling a finished edit differs from
training at a smaller norm.

## What the edit changed

We replayed the fits again for a [post hoc check](FIRST_TOKEN.md).
Each timetable used three distinct hours, each represented by a single
token. That lets us separate two questions about the first step of
generation:

1. **Will it start a time?** On all 480 full requests (96 questions ×
   five seeds), the direct edit increased the odds of a listed hour
   relative to `CON`. The median number of actual replies starting
   with a listed hour rose from 0 to 31 per 96.
2. **Which hour does it prefer?** Comparing just the three hour tokens,
   the correct one ranked first on a median **61/96 before and 61/96
   after**. Individual rankings changed: 26 gains and 24 losses. Of
   the 70 complete successes, 66 already had the correct hour ranked
   first among the three before editing. Those 70 successes came from 21
   distinct questions. The original model preferred the right hour on 18
   of those 21.

There was movement beneath the unchanged median. The median paired
log probability margin for the correct hour over the swapped hour rose
from 1.34 to 2.21 across the five fits. The number of pairs where the
correct hour won on both sides rose from 17 to 18 out of 48. These
scores compare hours only; neither requires the model to generate one.

Even starting correctly often led to failure. Of **134 direct replies
that began with the right hour**, 70 completed the right time, 47 gave
the wrong minutes and 17 stopped after the hour. **Every one of those
47 wrong times ended in `:00`**. They came from 15 distinct questions.
None of the timetables contained an on-the-hour departure. The protected
edit started with the right hour 28 times and stopped there all 28 times.

The tendency to fill in zeros also appears in the earlier records. On
the [original transit test](../fields/README.md), 36 of 46 wrong minutes
after a correct hour were `00` under direct greedy decoding; 32 of those
had no `:00` anywhere in the prompt. Only one of 39 time answers in the
original training data was on the hour. This is a retrospective count
using the existing grades.

The clearest effect under the original rules was getting the model to
start a time. There was also some improvement in selecting an hour on
the plain prompt (median 58 to 63 out of 96). Neither result established
reliable extraction across wordings.

## What this means for Moltar

For this grammar, match the ID to the evidence, check for missing or
conflicting reports and serialize the verified fields in code. The
[existing parser](../fields/controls.py) passed all 576 fresh full-format
time and gate cases, ignored-last intent requests and number comparisons
combined. It knows this grammar. A free-form input would need its own
validation.

For model research, the next useful test is whether a small edit can
increase the preference for the correct **complete** value over a wrong
value from the same prompt. Both options should have identical formatting.
Change which fact is correct, hold out wording and require both members
of a pair to pass. Track abstentions separately. This would test whether
the model learned to follow the evidence even when changing the response
format cannot improve the score.

## Checks and limits

The [archive](records/records.sha256) covers 3,648 frozen replies, 6,720
replies from the scaling comparison including its zero controls, 1,632
candidate sequences and 3,840 first-token checks. Recomputing candidate
scores from the output head and cross entropy reproduced every log
probability. All first-token winners matched the complete runs.

Uncached, unpadded individual evaluation reproduced 3,526/3,648 frozen
replies exactly. Of 122 differences, 32 changed a grade (15 gains, 17
losses). The single-line plain result was 91/96 instead of 92/96.
The primary comparison and the original JSON score were unchanged.
The zero-edit arms agreed across all five fits. Versus the standalone
baseline, one of their 336 answers differed (`06:30` vs `06:15` for
`06:51` at plain row 81); both failed. We kept the original batched grades.

This is an exploratory behavioral diagnosis on 24 fresh numerical blocks
and two wordings, with repeated conditions. It does not identify a neural
circuit or establish transfer to arbitrary text, larger models or the
handset. All prior grades and decisions stand. No production changes.
