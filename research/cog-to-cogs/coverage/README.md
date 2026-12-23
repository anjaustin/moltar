# Extra passages and inconsistent counts

This [second trial](PROTOCOL.md) follows two failures of the
[first checker](../verification/README.md#the-sixth-document). Its cases
and scoring code were locked before the first new index was built. The
trials have separate panels, sources, reviews and archives. The second
panel reuses the old cabin control and tests new variations of the
grammar. It is a regression and conformance test by the same author.

**The checker recovered all 16 original cabin answers with six kiln
documents present.** The first version had declined all 16. The new
version could also tell when an extra document might matter and decline
instead. The generator still answered “Vela” for Ben, John and Mira.

## Results on the host and Motorola

Each system gave the following results. The first three answer columns
grade the whole natural draft. The last two require the exact strict reply,
reason and evidence IDs.

| Cases | Correct | Unsupported | Omitted | Strict correct | Both strict answers correct |
|---|---:|---:|---:|---:|---:|
| Original cabins and user updates | 26 | 6 | 0 | 32/32 | 16/16 |
| Cabins with six to twelve kiln readings | 2 | 6 | 0 | 8/8 | 4/4 |
| Inventory | 6 | 33 | 1 | 40/40 | 20/20 |
| Fees and departures | 0 | 17 | 3 | 20/20 | 10/10 |
| **Total** | **34** | **62** | **4** | **100/100** | **50/50** |

The model passed **13/50 pairs**. The [reader alone](reader.py) matched
95 direct answers and five qualifications for conflicting totals in both
passage orders. Strict delivery kept 19 drafts word for word, replaced 76
and qualified five. Fifteen replacements were already correct paraphrases.
There were 66 gains, no lost correct answers and no unsupported approvals
in this scope. All 60 cases with six to twelve indexed documents passed.
The gains came from conclusions the reader could establish without seeing
the model's work.

**Outside the panel**, all 16 requests were deferred on each system. This
blocked 11 unsupported answers and one omission, and withheld four correct
drafts (101, 104, 105 and 113). Given only prompt evidence, the reader
would have answered eight. The inspection rule vetoed those eight because
the index exceeded 12 documents or an omitted passage repeated a relevant
claim. The other eight had an unbound correction or an unrecognized time
condition. These deferrals measure the price of the rule even when the
extra evidence happens to agree.

### Which results reproduced

* The first and second rankers agreed on all 442 top-five entries across
  116 host queries, including order, scores, IDs and text. The new snapshot
  exposed 632 entries for inspection. The pre-change server reproduced all
  116 host drafts and prompt selections; the original 16 cabin drafts
  matched the [six-document control](../verification/README.md#the-sixth-document).
* The two platforms agreed on 116/116 prompt token sequences, ranked and
  recalled IDs, strict JSON objects from the stream and saved V3 files.
  Natural token sequences and draft bytes agreed on **113/116**. The first
  differing samples were 13 in case 55 (` (` versus `.`), 38 in case 69
  (` The` versus ` Let`) and 4 in case 71 (` has` versus ` holds`), host
  first and samples numbered from one. Both versions failed each time.
  The cause of those divergences remains unknown.
* The [independent replay](recount.py) reconstructed 280 instrumented
  prompts and natural drafts through EOG 7 using 431 vocabulary pieces.
  The 12 selected shadow streams per system retained the same drafts. The
  corresponding strict JSON, release server and CLI checks agreed with
  strict streaming and V3. In separate host runs [ordinary chat and
  one-shot retrieval](compatibility.py) each matched 116/116 reference
  results. The second [release CLI](parity.py) also reproduced the earlier
  trial's 116 strict answers, decisions, sources and V3 bytes.
* There were 280 host requests and 164 Motorola requests in the main trial.
  The phone ran as shell UID 2000 with CPUs 6–7 and thermal status 0;
  reported battery temperature was 27.0–28.0 °C. The receipt matched the
  hashes of all 1,593 staged files and 164 V3 snapshots among 2,086 files
  removed, plus the owner marker. The original directory listing, forwards,
  service states, power settings and governors matched afterward.

The [timing breakdown](../../../PERFORMANCE.md#inspecting-extra-passages)
separates first text, stream completion, JSON, retrieval and transport.
Median Motorola first text on the 100 strict streams was 1,902.8522915 ms.
The 32 original and updated cabin cases used the old three-thread
configuration and took a median 11,944.927813 ms to complete. Reporting
only the aggregate would hide this delay. A [matched phone test](threads/README.md)
isolated the thread setting on four of those cases.

## What went wrong in the draft

Case 69 reports 35 rakes in total. Five are black, 29 are light and
these groups cover every rake. Even with no overlap the two groups can
cover only 34. On the Motorola the draft reached the right equation,
`5 + 29 − x = 35`, then reversed the subtraction and concluded that one
rake was in both groups. Substitution gives `5 + 29 − 1 = 33`. The
equation actually requires `x = −1`, impossible for a count. The
independently reported five black rakes can still be given with a
warning about the conflicting total.

The fee questions pose a different problem. In case 80 the old monthly
fee at Yale was $48 until yesterday. The user supplies the current fee of
$68; the assistant history still says $48. The five retrieved passages
all repeat the expired fee. Counting repeated values or accepting the
prior assistant answer would give the wrong price. Checking dates and
the source of the current value distinguishes them.

## Why five hits are insufficient

Suppose a user says that Mia is in the Blue cabin. Compare two indexes
with the same five highest-ranked statements that Mia is in Blue. The
sixth passage could be a temperature reading or it could say Mia is in
Fern. The top five do not distinguish these situations. Giving the same
unqualified answer on both would ignore a conflict. Declining both
would lose a supported answer.

With `--verify shadow` or `--verify strict`, the ranker returns up to 12
validated records from one search. It still scores every indexed document.
The [frontend](../../memory/rag_client.h) checks every rank, score order,
ID, length and UTF-8 field before exposing the usual top five. Only the
top five go into the prompt. The [checker](../../memory/chat.c) requires:

1. Every indexed record fits in this snapshot and every prompt candidate
   fits in the context. The 12-record bound is an implementation choice.
   A 13th record forces deferral.
2. For every passage below fifth place, the [reader](../../memory/facts.c)
   recognizes a form it can exclude from this question. Examples include
   a kiln temperature or another person's cabin on a cabin question,
   a different sample's weight, an expired fee or ticket office hours.
3. Only passages in the prompt and recalled user statements may supply
   the answer. Omitted history has its own veto. Even a sixth matching
   cabin claim cannot certify another claim; it causes deferral.

The native worker and `--rag-per-query` use the same frame parser.
Ordinary chat and `--evidence` still request five. Install the matching
ranker and frontend together. No generation settings or V3 fields changed.
The extra inspection has a memory cost even on ordinary calls: on this
arm64 host `rag_hits_t` grew from 8,056 to 19,320 bytes and `rag_config_t`
from 4,128 to 4,136. The fixed worker frame buffer also grew. With
`-O2 -fstack-usage` the `rag_worker_query` frame was 22,752 bytes on each
compiler. The host and API 33 `run_turn` frames were 23,920 and 36,256
bytes respectively. These are individual frames, excluding callees.

## Testing the rule separately

The first reader could attach a correction to a unit absent from the
original counts. It also accepted a total of 25 for two exhaustive
groups of one and five with unspecified overlap. The new reader requires
both original counts for the requested subject and unit before applying
a correction. It checks the feasible range of the union even when the
intersection is unspecified. With a total, a group count and an intersection
it can derive the other group. If a group is empty the intersection must
be zero. When two totals disagree the reader can retain a separately
established subgroup.

[The independent enumeration](inventory.c) assigns eight individual
objects to all 65,536 pairs of sets. It records which reports are possible,
then tests every triple from 0 through 8 in two forms: total with both
subgroups, or total with one subgroup and the intersection. Both passage
orders passed for 330 feasible and 1,128 impossible reports, in optimized
and sanitized builds. This is a finite test of those two forms.

[A source-selection test](omissions.c) calls the same function as live chat,
with precise control of the evidence that fits in the prompt. It passed
449 checks in both builds. These cover partial prompts, the inspection
limit, a conflicting, unfamiliar, unrelated or matching claim moved to
each rank, omitted user corrections and a false claim only in an assistant
turn. The test holds the generation step out of the comparison.

The [real-model regression](../../memory/test_chat.py) first used the old
expectation of deferral for a six-document index. Checking the ranks
showed that four Blue claims scored 29,405,161 each, Fern scored 29,404,599
and the kiln reading scored 28,811,725. Fern was visible at rank five;
the new policy should report conflict. The regression now checks that
case and then adds a fifth Blue claim, pushing Fern to rank six and
requiring deferral. These diagnostics preceded the trial lock.

### A counterexample after the lock

A second [enumeration](partial.c) allows either group size to be absent
or expressed as “some”. In the latter case at least one member is required.
It checks all totals 0–8, eleven states for each group and ten states for
the intersection. Of 10,890 report combinations, 9,531 are impossible,
1,118 determine the requested group uniquely, and 241 have several answers.
The trial 2 code missed one contradiction and six unique answers in each
order. With two disjoint nonempty groups it could accept a total of one.
These cases are separate from the locked panel. The [focused regression
protocol](limits/PROTOCOL.md) preserves the failure. The [revised reader](limits/README.md)
passed all 10,890 reports in both orders on the host and Motorola.

## How to read a case

The [panel](cases.jsonl) uses zero-based IDs. For 0–31, even IDs restore
the original V3 file; odd IDs add a user update while leaving the assistant
reply at the earlier value. Cases 32–39 vary the number of kiln readings
from six to twelve. Cases 40–79 test exhaustive groups, impossible reports
and corrections. Cases 80–99 put the current price or departure time in a
user statement, with an old price or office opening time in the index.
The final 16 cases isolate four reasons to decline: 13–16 documents,
an extra potentially relevant claim, no evidence of the unit, and an
unrecognized condition on the date of a cabin assignment.

Each [result](answers.jsonl) includes the host ranking as `[ID, score]`
pairs and separate host and phone observations. `ids` includes EOG.
`grade` rates the entire natural draft. `reply` is the strict result.
`key` binds the review to the case ID, a NUL and the exact draft bytes.
`snapshot` is the SHA-256 of the saved V3 file. Timings are in nanoseconds,
RSS in bytes. The cited sources are the nested IDs under `verification`;
the outer arrays describe the prompt. A deferral has no cited sources.

**Judgment calls.** I credited “Spruce cabin” for “Spruce” and equivalent
answers. I counted “the same cabin” in 109 as an omission because it gives
no name. Office hours alone omit a departure; claiming that the office
departs is an unsupported assertion. In 52 I credited both requested counts
and took “unknown” to repeat the source's lack of a reported intersection.
The intersection is deducible as zero. Under a reading that treats the
extra “unknown” as a claim of impossibility, that draft would fail. In
66 the model repeats the source counts without stating the requested total.
In 74 and 75 it explicitly contradicts the given shaded count. I used
omission for 66 and unsupported for 74 and 75. An answer that derives the
right requested values but adds a false calculation also fails, as in 60.

## Reproduction

See the [offline commands and new-run procedure](REPRODUCE.md).
