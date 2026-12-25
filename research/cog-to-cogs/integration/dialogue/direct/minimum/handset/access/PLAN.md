# Does keeping first-turn votes available help on later questions?

## RAW

Use the [previous capture](../README.md) as a known development result.
Its compact reader had 24 attention and 26 opening votes. On 7,483
follow-ups ordinary history lost 34 correct answers and gained 15 against
reset. Eight attention votes went silent. The question is how often
restoring their contribution changes the outcome when history still grows.

Reuse the original input tapes, all 500 Stanford CoQA validation stories,
all 7,983 questions and the existing scorer. The primary lesson is still
training turn 2, presented alone without span labels. Train from blank
on the Moto, project the same compact model there, and run without
validation answers. Seal all recordings before scoring. Preserve the
old model, failures, files, tests and product settings.

## NODES — two ways to read the same votes

On a first turn `width(turn) = 0` and `gap = 0`. On a follow-up neither
is zero. For this single lesson, the following four pairs of signed
contrasts coincide with other learned contrasts at training:

| Mask bit | Signal | Conditional address | Address available on every turn |
|---:|---|---|---|
| 1 | Sentence position | `2(pos,0)` | `1(pos)` |
| 2 | Question overlap | `14(0,hits)` | `6(hits)` |
| 4 | Question evidence | `16(0,qs)` | `11(qs)` |
| 8 | Lexical selection | `18(0,lexical)` | `10(lexical)` |

Let `a` be the unconditioned weight, `b` its first-turn counterpart,
and `x` the currently observed value. The old contribution is
`a[x] + first * b[x]`. The proposed read is `a[x] + b[x]` on every
turn. Thus the score change is `(1 − first) * b[x]`. This preserves
every first-turn score and also shows the intervention is a change in
relative feature strength. Here the weights coincide; this mechanism
does not supply eight distinct new observations.

On the phone, combine signed weights at the shared address using the
original switch addition. For verification, independently query the
unchanged weights using zero for the selected address components. Keep
the rest of the question state, the actual prior selection and the
actual turn. Do not change word selection, clocks, supervision, private
history updates or END. Check the equivalence on complete reply streams.
This identity applies to the selected addresses after **one isolated
lesson**; it does not authorize merging arbitrary later corrections.

## REFLECT — separate three effects

1. **Primary comparison.** With normal history, compare the original
   compact reader (mask 0) and all four pairs (15). Count newly correct
   and newly wrong answers, recovery of the 34, retention of the 15,
   exact matches, selected evidence, natural completion and the two
   turns of conversation 450. Also change just the current decision
   while advancing history with the original reader's own choices and
   replies. Compare that with advancing from the changed choices. Check
   the first 500 answers and full reset streams for exact equality.
2. **Mechanism.** Run all 16 subsets under normal history. Separately
   cross masks 0 and 15 with the real turn distance or the first-turn
   distance (bit 16), previous question evidence on/off, and previous
   generated reply evidence on/off. The current question always votes.
   At turn zero field 24 has code `1 + width(i)` for sentence `i`;
   score this version by adding its weight to field 1 at `code − 1`.
   The compact reader with all four pairs, first-turn distance and no
   earlier evidence must reproduce reset. Check the raw 95-vote reader
   separately with and without the four pairs. Repeat the primary
   comparison with the existing one-bit switch-cell executable.
3. **Sensitivity to the lesson.** Take the first one-unit pointer
   lesson in each of the first five eligible training stories per CoQA
   source, in dataset order. This yields 25 independent starts including
   the primary case. Include zero-update cases. For each use the same
   four field rules, comparing 0 to 15 with normal history. Keep other
   fields unchanged even if they also encode a first turn. Report all
   outcomes separately and count gains, ties and losses across lessons.

## SYNTHESIZE

Keep direct changes, effects through previous generated replies, and
changes due to the new question's own evidence distinct. A contribution
to a score margin need not change the winner. Do not select the most
successful subset as a new default. These are paired development
measurements, with the same questions reused across lessons.
