# Recovering answers when frozen Liquid defers

**The revised local engine reduced refusals from 366 to 1 on 768
schedule changes.** It kept all 402 correct answers from P0 and gave
365 more. No wrong time was delivered in this follow-up. The test
used new buses, times and surrounding notices within 24 known phrasings.
Both systems could read the same phrasings.

[Full results and failures](RESULTS.md) · [Run it](REPRODUCE.md) ·
[Initial plan](PLAN.md) · [Follow-up plan](VALIDATION.md) ·
[Decision code](verified.py)

## What changed?

> Bus 104 had 18:24 replaced by 19:24.

Liquid chose the old time when it scored that sentence alone. P0
withheld. The revised engine had seen six other verified changes with
this wording. Each time, the second clock became current. It could
therefore answer **19:24** without running Liquid or retrieving a
historical departure time.

> Bus 104 has shifted from 18:24 to 19:24.

Same bus, same clocks. There were no verified examples of this wording.
The engine exchanged the two clock values and asked Liquid to score
both options again. Liquid kept favoring `18:24` in both sentences.
The scores barely distinguished which position was current. This was
the one refusal. Keeping it prevented the single reading's wrong answer.

See both requests and two other examples from the follow-up, offline:

```sh
S=research/cog-to-cogs/adaptation/experience/recovery
python3 -IBS "$S/explain.py"
python3 -IBS "$S/p1.py" ask 671 'Bus 671 had 01:07 replaced by 20:10.'
```

## Three ways to justify an answer

1. **Use explicit evidence.** Preserve P0's treatment of literal times,
   absent buses, conflicting reports and unsupported text. For four
   supported “no longer” forms, a [handwritten rule](withdrawal.py)
   excludes the time that the notice withdraws.
2. **Reuse verified feedback.** Require six distinct other clock pairs
   with the exact same [positional text signature](../engine.py) and
   unanimous verified roles. An explicit deferral or conflict on that
   signature blocks the decision. The original 128 lessons cover eight
   forms. [Twelve synthetic changes](reviews.py) teach two more. The
   140-lesson snapshot is 126,616 bytes, excluding the model and research
   records. An answer never becomes a lesson automatically.
3. **Check a model decision.** Otherwise try the original router. If it
   lacks examples or its best actions disagree, [exchange the clocks](recover.py)
   and compare how Liquid's scores move. Require the result to be strong
   enough and agree with at least six of seven substitutions using other
   buses and times. These votes were computed once. The comparison can
   cancel a preference for a particular clock value.

In the follow-up, 448/768 decisions used the first two paths without
live inference. Of the remaining 320, 150 needed the exchanged reading.
All 192 controls, including ambiguous and conditional notices, returned
their expected decisions without inference.

## Why the boundary matters

The first locked P1 test **failed**. Seven substitutions agreed that a
time stated as “no longer” active was current. P1 returned that withdrawn
time on all 72 examples of one phrase. The withdrawal rule and extra
lessons were developed afterward. The [first grade](results.jsonl) and
[fresh follow-up](validation/results.jsonl) are separate.

A simpler control using the withdrawal rule and cached votes by phrase
answered all 768 follow-up requests correctly. The wordings here each
have a fixed answer position. This limits what the result establishes
about learning or reasoning beyond these forms. The strongest evidence
for feedback is the controlled comparison: adding twelve examples to
the same revised engine resolved **28 of its last 29 refusals**.

This is a local Python research prototype using restricted clock choices
and frozen BF16 LFM2.5-350M on an M4. Production chat and the Motorola
LFM2-350M Q4_0 system are unchanged.
