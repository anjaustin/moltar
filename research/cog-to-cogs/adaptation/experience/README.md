# P0: external feedback for frozen LFM2.5-350M

**The local prototype works. It missed the reliability target.** It can
learn from a verified correction, persist the lesson and use it to choose
an answer for a different bus with different times. On unfamiliar wording
it answered **380 of 768** questions. It gave no wrong times in this test.
Reading just the relevant sentence answered **754** correctly and gave
**14** wrong times.

[Run it](REPRODUCE.md) · [Frozen plan](PROTOCOL.md) · [Full results](RESULTS.md) ·
[Decision code](engine.py) · [Archived signals](records/records.sha256)

## Try it now

From the checkout root, no network or weights needed:

```sh
S=research/cog-to-cogs/adaptation/experience
python3 -IBS "$S/p0.py" demo
python3 -IBS "$S/p0.py" show 904
python3 -IBS "$S/p0.py" ask 278 'Bus 278 leaves at 13:03. Bus 278 leaves at 13:46.'
```

`demo` and `show` recompute decisions from recorded scores and activation
signatures. `ask` reads your evidence. For a new revision, use the
[live commands](REPRODUCE.md#live-questions-and-explicit-feedback) with
the pinned local checkpoint and a feedback snapshot. `seed` builds one
from the 128 verified lessons; `teach` adds a checked outcome to a new
snapshot. No response is accepted as feedback automatically.

## What did the memory do?

Consider request [904](records/signals.jsonl#L906):

> Bus 6991 leaves at 22:57. Bus 2878 currently leaves at 14:42 and originally left at 10:59.

Asked when 2878 leaves now, Liquid's scores on the full notice favored
`10:59`. Its scores on the second sentence alone favored `14:42`.
The memory retrieved seven earlier notices in which one departure replaced
another. Here is how the available actions had performed on those notices.

| Action | Earlier successes | Answer here |
|---|---:|---|
| Score with the whole notice | 6/7 | 10:59 |
| Score with the relevant sentence | 7/7 | **14:42** |
| Use the first time in that sentence | 7/7 | **14:42** |
| Use the second time | 0/7 | 10:59 |
| Withhold | 0/7 | — |

The two top actions agreed. The response was `TIME`, `14:42`, source 2.
In [request 1406](records/signals.jsonl#L1408) the same two actions
again had seven successes each. This time both model readings favored
the obsolete `10:46`, while the first mention was the correct `10:19`.
The engine withheld the answer. These examples were selected after grading.

The bank stores the correct **position** in each example and which
positions the two model readings preferred. It cannot supply a past bus's
time as today's answer. The snapshot holds 128 lessons in 115,780 bytes
of JSON, including two digests per lesson. That excludes model weights,
runtime memory and the research archive.

## What runs locally?

1. **Read all the evidence.** Literal reports, missing IDs and incompatible
   reports have an exact path that never calls the model. Unrecognized
   wording, malformed clocks or multiple updates for the requested bus
   give `ABSTAIN`.
2. **Measure the two readings.** [Frozen Liquid](liquid.py) scores clock
   continuations through the end token with the full notice and with just
   the relevant sentence. Only the two clocks in that sentence can be
   delivered. These are externally ranked alternatives, separate from
   free generation.
3. **Look for similar experiences.** Keep the words before, between and
   after the clocks in separate character fields. Take the difference
   between two 1,024-coordinate internal states immediately before the
   clocks and compress it to positive and negative bit planes. Search up
   to 2,048 verified lessons. Each unordered pair of times gets at most
   one vote; the current pair gets none.
4. **Commit or decline.** Require seven sufficiently similar examples,
   at least six successes for the best action, and agreement among tied
   winners. Return a typed decision with source sentence numbers, reason,
   vote counts and neighbor IDs. `UNKNOWN` means absent in a complete
   supported notice. `CONFLICT` identifies incompatible reports.
   `ABSTAIN` means the engine could not justify a decision.

This Python research implementation draws on
[SSTT's positional representation and exemplar ranking](https://github.com/EntroMorphic/sstt/blob/66dc259187766d3f95dc5b6f48ec3bd3bb13c092/docs/architecture.md)
and [Mogwai's character encoding](https://github.com/EntroMorphic/mogwai/blob/54f0beaf1b685a60bee9b4164b02389b72189f0c/c/src/router.c)
and [rejection policy](https://github.com/EntroMorphic/mogwai/blob/54f0beaf1b685a60bee9b4164b02389b72189f0c/doc/MOGWAI_METHOD.md).
It uses its own retrieval, action votes and evidence checks. Neither
upstream library is required. The experiment ran on the M4 with BF16
LFM2.5-350M. Production chat, saved conversations, the original
LFM2-350M Q4_0 and the Motorola build are unchanged.

## The decision

**Keep this experimental.** On the rewrite panel, adding the activation
signature to an otherwise identical router enabled 196 more correct
answers, mostly one rescheduling construction. The familiar panel missed
the separate criterion for an activation benefit. Neither panel beat
the sentence-only reader on strict changed pairs. A handwritten reader
that knows the meaning of all sixteen forms solved every request.

The feedback set contained **no failures of the sentence-only reader**.
The bank could learn that focusing often helped. It had no examples of
when that particular action went wrong. Negation and replacement found
no qualifying neighbors at all. That is a specific limitation of the
experience available to this prototype.
