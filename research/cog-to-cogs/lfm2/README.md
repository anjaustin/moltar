# What can the switching fabric contribute to frozen LFM2?

On the Moto G Power 5G (2023), a learned source position and a private
set of possible continuations raised complete timetable answers from
145 to 166 of 208. On CoQA, the same intervention reduced word F1.
There the useful signal went the other way: comparing two complete
reader answers with LFM2's full draft raised exact matches from 117 to
131 of 500. Learning to select phrases shared by the draft and passage
then gave a [combined result of 189](interval/README.md). Those panels
had been exposed during development.

The [red team](redteam/README.md) reproduced 189/500 from raw records.
On a separate SQuAD Adversarial challenge, the frozen combination
answered both versions correctly on 189/787 pairs, up from 137 for the
prior selector. A distracting sentence broke 113 correct answers.
Using the passage only to filter the phrase candidates scored 197 pairs.
Raw CoQA and SQuAD texts and generated drafts remain in the local `build/`
recordings and are not distributed; the checked-in ledgers contain indices,
marks, prompt hashes and other aggregate records.

The [independent MEM experiment](evidence/README.md) made all 64
previously unreachable answers available. It ranked 12 first and
recovered five pairs after arbitration. The switch gained 34 pairs
and lost 31, reaching 192/787. Every possible table using its four
signals failed the requirement to recover a lost answer while keeping
all 189 earlier paired successes.

[Offline recount](#reproduce) · [Original experiment index](archive/evidence.json) ·
[Stand-alone benchmarks](archive/standalone.json) · [Reader training](../integration/dialogue/direct/README.md)

## RAW — preserve the question, sources and complete answer

Both LFM2-350M and LFM2-ColBERT-350M used the frozen Q4_0 checkpoints
in the index, with llama.cpp at `2cce9fddb7064da34bf69a8539cebd8032713011`.
Greedy generation ran to the model's own end. No response-token limit
was applied. The initial host runs reproduced the original 1,300 control
generations. The original optional evidence extraction failure remains
in the local archive. [Native retrieval](archive/rank.py) used the
original full-row MaxSim ranking.

The synthetic panels require a supported **whole reply**. The
[CoQA scorer](../integration/dialogue/metrics.py) uses normalized exact
match and word F1 against one human answer. These metrics reward
different things. A longer explanation may contain the correct short
answer and fail exact matching. The same AI designed the experiments
and reviewed unmatched synthetic forms. Replay preserves those grades.

## NODES — where a decision can change

* [Position and growing set](archive/follow.py). Keep both passages in
  LFM2. The trained reader proposes a position in one of them. Require
  source agreement with ColBERT. When the generated prefix admits several
  source continuations and the forecast is among them, take the token at
  the proposed position. Advance the remaining matches privately. Every
  emitted ID enters GEN. The sources in MEM stay unchanged.
* [Two forecasts](archive/together.py). A second context reads just the
  selected source. Advance both with the same emitted prefix. The second
  can decide when both proposals occur exclusively in that source.
  [Combining them](archive/merge.py) commits to the position path on its
  first match or to the second forecast on an earlier change. This
  post-run replay uses identical prefixes up to the decision.
* [Two complete answers](archive/whole.py). Compare the two trained
  readers' replies with a naturally completed, ordinary LFM2 draft.
  If exactly one occurs as a contiguous sequence of words and punctuation,
  select that entire answer. Resolve ties with a fixed reader. The
  switches were supplied; the opening scores and readers were learned.

## REFLECT — controls and limits

| [Initial host questions](archive/joint.json) | Ordinary | Opening only | Growing set | [Combined](archive/merge-01/results.json) |
|---|---:|---:|---:|---:|
| Time, 1,484 | 1,172 | 1,286 | 1,455 | 1,455 |
| Destination, 384 | 256 | 256 | 256 | 278 |
| All, 1,868 | 1,428 | 1,542 | 1,711 | 1,733 |
| Both facts about the same bus, 384 | 221 | 221 | 251 | 272 |

The combined path gained 308 and lost three. Waiting for the first edit
scored 1,675. Checking the current match at disagreement scored 1,732
([timing controls](archive/merge-01/disagreement.json)). Independent CPU
replay verified the [3,242](archive/replayed-follow/verified.json) and
[15,637](archive/recomputed/checked.json) newly visited prefix states.

| Separate live panel | Ordinary | Growing set | Gained | Lost | All answers in group correct |
|---|---:|---:|---:|---:|---:|
| [Host, 996](archive/mac-build-01/results.json) | 756 | 889 | 155 | 22 | 221 → 359 / 426 |
| [Motorola, 208](archive/arm-build-01/results.json) | 145 | 166 | 28 | 7 | 56 → 80 / 104 |

The phone inputs are a [subset of the host inputs](archive/cross-live.json).
All grades agreed. The [median paired change](archive/arm-build-01/delay.json)
on the phone, including opening and excluding retrieval on both sides,
was +1.919 ms. Retrieval, opening and switched generation together had a
median of 959.904 ms. The phone used the full 19,238,148-byte reader.
The earlier 868-byte reader came from a different one-lesson study.
Both contexts together and the whole-reply selector have no phone timing.

* [Locality](archive/nearest-01/results.json): choosing a nearby number
  also scored 889 on the host. The two readers traded 16 successes each.
  With the position switch, all 144 three-bus schedules passed, explicit
  reversals fell from 6 to 0 of 32 and unknown assignments stayed at 0 of 48.
* [Hindsight](archive/address-01/results.json): choosing between the two
  existing replies permits 911 successes. Searching every position of the
  winning source on the remaining 85 questions recovered 26 more literal
  answers and 23 awkward but explicit “not specified” qualifications.
  That gives 960 with those judgments, 937 excluding the new qualifications.
  The search had access to the answer key.
* [ColBERT](archive/matches-01/findings.json): substituting “reversed” for
  “correct” changed 256 comparisons in eight pairs. No winning row or
  retrieval score changed. A [maximum per document position](archive/matches-01/coverage.json)
  retained all eight differences. This establishes visibility only.
* [Neural state](archive/carry-01/results.json): exchanging generated KV
  changed all 100 directed token margins and transferred one of four
  differing winners. Adding prompt KV and short-convolution histories
  transferred all four. The effect of generated keys [changed sign](archive/carry-01/paths.json)
  with other state on 41 of 50 prefixes. The earlier [WikiText study](../sets/README.md)
  used discrete keys and row postings.

### First questions from all 500 CoQA validation conversations

All [2,000 completions](archive/coqa-first-01/results.json) reached EOG.
Direct intervention changed 66 replies. Exact matches stayed at five;
F1 fell from 0.2441 to 0.2378. In the ordinary drafts, 490 were longer
than their reference and 354 contained it. In the switched drafts, 340
contained it. On a resignation question the switch replaced `201` with
`195` from the ordination date 1951. LFM2 finished the year as 1955.
The baseline had given the supported resignation year 2013.

Even allowing a choice of **any one starting position or no intervention**
permits [eight exact matches](archive/coqa-bound-01/results.json) under
this rule. Of 174,901 positions, 1,847 belonged to already solved
questions, 159,125 could never change the answer and 13,833 yielded an
incompatible prefix. The remaining 96 ran to natural completion. Seven
positions corrected three answers. The [bound](archive/first_ceiling.py)
concerns normalized reference wording under this fixed circuit.

| [Whole-reply choice](archive/whole-results.json) | Exact / 500 | Word F1 |
|---|---:|---:|
| Reader trained with spans | 117 | 0.3491 |
| Reader trained on answers alone | 120 | 0.3548 |
| Shorter reply, ties to span reader | 127 | 0.3615 |
| Match to LFM2, ties to span reader | 131 | 0.3812 |
| Match to LFM2, ties to answer-only reader | 134 | 0.3926 |

With the span reader as default the match circuit [gained 14 and lost
zero](archive/whole-paired.json). All gains came on the 465 stories
absent verbatim from training. Each of the 499 nonidentity cyclic shifts
of the drafts scored 116–118. With the other default the circuit gained
15 and lost one relative to that reader. Of the 66 unique matches,
30 offered an exact candidate and the circuit selected it on 29.
Neither reader matched on 358 of the full 500 questions.

## SYNTHESIZE — learning the decision

The [new preference experiment](choice/README.md) recovered the original
131/500 rule from CoQA feedback. Adding the relative answer lengths
gave 133/500. Even a perfect choice between the two readers could only
reach 142. On 212 of the 358 questions both readers missed, a complete
answer occurred as a phrase shared by the passage and the LFM2 draft.
That last count measures availability with the answer key.

The [interval experiment](interval/README.md) trained a fresh bank on
745 completed CoQA training drafts. It selected both endpoints of a
shared phrase and scored 179 exact on its own. Keeping the previous
joint choice when either reader matched the draft gave 189, gaining
81 and losing 25 against 133. Every gain came from a question both
readers missed. Every loss came from a question with no exact shared
phrase. Both new studies ran on the host.

## Reproduce

From a checkout, use Python 3.11+ and the standard library. The recount
compiles the original sealed sources, including the starred subscript
in `archive/together.py`.

```sh
python3 -IBS research/cog-to-cogs/lfm2/recount.py
```

This verifies all 66 archived program files, prior benchmark files and
the exported summaries. It recounts the [case decisions](archive/outcomes.jsonl),
paired timings, exact gains, losses and F1. Each line begins with its
panel. [Export](export.py) defines the fields. The two `whole-*.json`
files omit text examples. Internal hashes in those files refer to the
original local records. This check reuses recorded grades.

The original programs under `archive/` are immutable snapshots of the
local workflow. Run capture code only in a separate working directory
with its local dependencies. The original raw generations, source texts,
models, compiled programs, per-device inventory and failed attempts
stay under ignored build or temporary paths. The full verification needs
the original `build/cog-to-cogs/lfm2-reader-01` tree, prior runs,
native libraries, temporary model directory and pinned Python environment:

```sh
B=build/cog-to-cogs
"$B/wikitext2/env/bin/python" -IB "$B/lfm2-reader-01/evidence_index.py"
"$B/wikitext2/env/bin/python" -IB research/cog-to-cogs/lfm2/export.py "$B/lfm2-export-repeat"
diff -r research/cog-to-cogs/lfm2/archive "$B/lfm2-export-repeat"
```

Use a fresh export destination. Neither verification contacts the phone.
