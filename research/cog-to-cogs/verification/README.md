# Opt-in source verification

**Version note.** This page reports engineering trial 1. The
[follow-up](../coverage/README.md) changes the handling of extra indexed
passages and inventory constraints. See [current behavior](../../../ARCHITECTURE.md#answer-verification)
for the live policy. The first archive preserves the exact sources measured here.

The [shared chat implementation](../../memory/chat.c) now has an experimental
answer policy. The [reader](../../memory/facts.c) receives the question and
evidence before the first model token. It works without a model. Generation
still runs normally to EOG. A comparison with the complete draft decides
whether the original bytes match the reader's answer. This tests an engineering
response to the [one-word reversal](../challenge/README.md). It supplies no
new explanation of how LFM2 represents a subject internally.

* `--verify shadow` streams and stores the model answer, even when the reader
  disagrees. Inspect the decision in CLI stderr or the `verification` field
  on either chat route.
* `--verify strict` holds the draft until completion. A supported answer is
  retained verbatim if identical, otherwise replaced. An uncertainty or a
  refusal also replaces the draft. A single streamed delta, the final result
  and the saved exchange must agree. An interrupted generation still fails.
* With neither flag, the checker does not run. The [HTTP and memory
  contracts](../../../ARCHITECTURE.md#answer-verification) describe the IDs,
  decision reasons, evidence limits and failure behavior.

## Results on the host and Motorola

On the 100 questions written for this grammar, each system went from **53
complete model answers to 100 checked answers**, and from **15 to 50**
successful pairs out of 50. Both sides of each pair had to pass. The reader
alone also got 100/100. This is conformance to a specification I wrote and
tested. It does not establish general reliability.

| Questions | Correct natural draft | Unsupported | Omitted | Strict correct |
|---|---:|---:|---:|---:|
| Buses | 21 | 19 | 0 | 40 |
| Inventory | 10 | 10 | 0 | 20 |
| Fees | 7 | 3 | 0 | 10 |
| Calendar | 4 | 4 | 0 | 8 |
| Mass | 8 | 1 | 1 | 10 |
| Recalled cabins | 3 | 9 | 0 | 12 |

The action counts were identical on the two systems. Strict mode kept 15
answers byte for byte, replaced 73 and qualified 12. **38 replacements
were already correct.** The other 35 repaired 34 unsupported answers and
one omission. All 12 qualifications corrected unsupported assertions.
No incorrect draft was approved and no correct answer was lost in scope.

In all four `correct`/`reversed` pairs the model repeated its answer.
For example, J and R were printed at 03:48 and 04:02. J goes to Dale,
R to Cove. The draft gave Dale twice. The checker answered Dale for
`correct` and Cove for `reversed`. On the separate 16 challenges it
declined every request, blocking seven unsupported replies and one omission
but **withholding eight correct answers**. Across all 116 requests this
gives 100 checked answers and 16 deferrals. Releasing the draft on every
deferral would deliver eight failures. These are the frozen trial-1
results; later reader revisions changed 13 of the 16 transfer decisions
(see [live reader check](#live-reader-check)).

The host's pre-change and new unflagged responses and V3 files matched
shadow without the added metadata on 116/116 cases. The [vocabulary
replay](pieces.py) reproduced all 696 instrumented prompts and drafts
through end token 7 from 450 distinct pieces. Within each system every
shadow/strict triplet agreed on prompt and sampled IDs. The release CLI and
server agreed on 16/16 checks per system. Across systems all 116 prompts,
ranked IDs, recalled IDs, strict deliveries and strict snapshots matched.
**115/116 natural drafts matched.** In case 50, both said “The Market has
25 baskets in total” before choosing different punctuation at sample 10
(host comma, phone period). Both missed the correction to 33 baskets,
six wicker. The cause of that token difference is unresolved.

On the phone, strict streaming delayed first text by a median **179.586667
ms** in paired comparisons. [Timings](../../../PERFORMANCE.md#checking-a-complete-answer)
separate retrieval, verification, first text, completion and transport.
The handset completed 380 requests, all at thermal status 0; reported
battery temperature ranged from 26.0 to 28.0 °C. The cleanup receipt
accounts for all 687 staged files among 1,828 files removed, plus the
owner marker. Before/after listing hashes, forwarding, services,
power settings and governors matched.

## What the reader can establish

| Question and evidence | Operation and limits |
|---|---|
| “Which bus leaves first and where does it go?” with named same-day departures and routes | Convert `HH:MM` to minutes, resolve label qualifications within the timetable, compare named subjects, then look up the chosen bus’s route. Can also ask for time, route, first or last separately. Up to eight distinct identifiers. |
| “How many tiles does the Studio have, and how many are red?” | Honor an explicit total, complement, two-group correction or exhaustive union with stated overlap. Known subgroups can survive a missing or conflicting total. An unquantified intersection does not imply disjoint groups. |
| “Which language is today's tour in?” | Validate the numeric day against the month, then choose the odd/even rule. No year is given; February permits 29. |
| “What is the current monthly fee at Wren?” | Exclude an expired price and distinguish a never-approved proposal from a current dollar amount. |
| “How heavy is the tiny sample in grams?” | Convert integer grams or kilograms with up to three fractional digits to whole grams exactly. |
| “Which cabin is Jo staying in?” | Resolve a user `Update:` or `Correction:` chronologically. Check for conflicts with documents. Recognize unrelated kiln readings and assignments to other people. |

The patterns are literal, case-sensitive English. Names and categories are
single ASCII words, up to 31 letters, treated as identifiers. Numeric fields
have at most eight digits; the kilogram integer part is at most 999,999.
Sentences, dates, entity spellings, units and roles must match the grammar.
The evidence is assumed to describe the same situation unless a recognized
qualification says otherwise. The system cannot establish the truth of the
sources, infer aliases, detect every ambiguity in a word, or establish which
document has authority outside those rules. Unfamiliar text can block the
whole check. This is especially restrictive in a conversation containing
earlier unrelated turns. Use a separate session and index for experiments.

## Reading the measurements

The [protocol](PROTOCOL.md), cases, sources and build identities were frozen
before the first passage was encoded:
`44cf03c46fdf9f68145000a6127c09861e64c18e3057bfcf4a422700f60fb03b`.
The 100 questions comprise 40 bus, 20 inventory, 10 price, eight calendar,
10 mass and 12 memory cases. There are 88 direct answers, five conflicts,
four explicit unknowns, two missing facts and one tie. An additional 16
cases test refusal. They include two six-document indexes, beyond the
five-result window. The independent reader sees all six documents and can
identify both a conflict and a consistent cabin assignment. The live checker
cannot see all six, even if the top five agree.

The [cases](cases.jsonl) use zero-based IDs. The [answers](answers.jsonl)
alternate host and phone. `draft` is the complete natural answer; `grade`
applies only to that answer. `reader` reports an independent call with
all sources and an empty candidate; its `decision` describes comparison
with that empty string. `check` records the live decision against the actual
draft, and `delivered` is the strict result. The strict result must match
both the frozen expected text and reason. Each question ran in a new
process. Where a history exists, the process loaded a real V3 snapshot
seeded with deliberately misleading assistant replies. This isolates the
source of an error. Continuing conversation and reloads have separate
tests in [test_chat.py](../../memory/test_chat.py).

The test server records the duration of the reader and final byte comparison
separately. These intervals exclude the history completeness scan, generation,
copying, delivery and storage. Client time starts with the POST and includes
retrieval and parsing; process startup, status/ticket requests and shutdown
are outside it. Each retrieval starts a fresh worker. The process RSS reading
uses `getrusage(RUSAGE_SELF)` and excludes the child encoder. Simultaneous
regression work on the host can affect timing, including the forwarded HTTP
client. These are measurements of this run, without a claim about warm
steady-state latency.

On the arm64 host the size of `chat_reply` changed from 65,644 to 66,176
bytes and `chat_t` from 80 to 88. `session_t` stayed at 39,168 bytes. The
reader uses automatic storage. With `-O2 -fstack-usage`, the static frame
reported for `fact_check` was 7,120 bytes on the host and 7,408 with the
API 33 arm64 compiler. Those are single frames, excluding callees.

**Judgment boundaries.** I wrote the cases and reviewed the drafts. Separate
programs verify the bytes and counts. They cannot make these judgments
independent. `C` accepts equivalent answers, including the parenthetical
“8 iron + 13 large” in case 42, “approximately 105 grams” for exactly 105
in 79, and the awkward but identifiable assignment in 92. `U` includes
an unsupported addition, such as the claim that the bus **leaves** Wells
in case 34, or a conflicting extra time when the bus label is right.
`O` includes a correct mass given only in kilograms when grams were
requested (86), and repeating the language rule without flagging an invalid
date (110). Case 105 describes the starting count, withdrawal and final count
in sequence. Case 112 is judged against the full evidence, including the
competing departure, even if ranking hides it from the prompt. The unrelated
geography control (115) gets credit for Lisbon.

## Live reader check

The [frozen panel test](test_verification.py) checks the archived trial-1
ledger and never calls the C reader. The current reader is checked by
[test_reader.py](test_reader.py) when `MOLTAR_FACT_TOOL` points to a freshly
built `fact-tool`; `research/check.sh` builds one and runs this check. All
100 positive cases still match the trial-1 decisions. On the 16 transfer
challenges the current reader returns `supported` for 100–107, 109, 113 and
114; `conflict` for 112; `missing` for 115; and defers 108, 110 and 111 with
the trial-1 wording. The historical [regression.py](regression.py)
expectations belong to the trial-1 reader sources; the current adapter is
[transfer/regression.py](../transfer/regression.py).

## What previous cases tell us

These are **retrospective software tests**, including grammar used during
implementation. [Replaying the saved sources](regression.py) in both passage
orders passed the following checks, without running LFM2:

| Saved cases | Questions checked in each order |
|---|---:|
| [Named assignments, comparisons and destinations](../relations/turns.jsonl) | 1,600 |
| [Four timetable forms](../relations/transfer.jsonl), original host cases | 224 |
| [Reversals, guesses, distractors and clock boundaries](../challenge/cases.jsonl), original host cases | 576 |
| [Two and three buses](../challenge/labels.jsonl) | 496 |
| [Inventory targets](../remedy.jsonl) | 100 |
| [June dates](../june/june.jsonl) | 120 |
| [July date variants](../july/july.jsonl) | 108 answered, 36 written ordinal dates declined |

On the [historical mixed set](../natural.jsonl), only **26/100** had an
answer or qualification: 20 inventory questions, two weight conversions,
two tour languages and two bus destinations. All 26 agreed with the recorded
targets on review. Of these, 15 model answers were already correct and
11 had failed. Of the 74 deferrals, **31** would withhold a correct answer
and **43** would prevent an error. Falling back to the recorded draft would
give 57 correct and 43 failed replies. These are offline combinations using
the original two texts. This limited coverage rules out switching ordinary
chat to strict mode.

On a [different historical mixture](../manifold.jsonl), the reader handled
just four of 120 questions, all monthly fees. It retained three correct
answers and qualified an unsupported proposed fee. Deferral would lose 58
correct model answers and block 57 unsupported replies and one omission.
The July test also isolates one language boundary: “Today is 9 July.” works;
“Today is the ninth of July.” causes deferral.

### The sixth document

The [old cabin failure](../NATURAL_RESULTS.md#when-unrelated-documents-compete-with-memory)
had **six** kiln documents in the index and five in the prompt. A separately
[locked host replay](cabins.py) loaded the original 16-turn V3 history before
each of 64 CLI requests. With either index size, the five ranked IDs were
`0,1,2,3,4`, the correct user turn was recalled and every shadow answer
matched the earlier result. Ben, John and Mira still got “Vela”.

With just those five documents in the index, strict mode gave the exact
cabin name on **16/16** questions. With the original six documents it
declined **16/16**. The sixth document is another kiln temperature. The
checker cannot establish that from the five retrieved passages. This
blocks the three errors but also withholds 13 useful answers. The
[follow-up](../coverage/README.md) tests whether one consistent index
snapshot can rule out omitted relevant claims while preserving the five
passages shown to the model.

Supplement freeze `9f4bb5562678ce14d7c40ed9203fa474c4b0367ab4ee542ea32c64f8dfdc36ce`;
record `8ff83a29a3fc862efe92829ce394636a54f12f788008bc50c7ac4a290338f917`.

### Arithmetic and evidence boundaries

[Boundary tests](boundaries.c) checked all 4,147,200 first/last comparisons
of two valid minute clocks in one sentence form, including 2,880 ties. The
oracle compared zero-padded clock strings. A second test enumerated 65,536
pairs of subsets of eight objects, checked the union by membership, then
removed coverage and overlap evidence and required a partial answer. All
511 malformed-source and altered-draft checks passed. Both optimized and
ASan/UBSan runs agreed. These tests cover the operations in those forms;
they do not measure language coverage.

Subsequent manual checks exposed gaps. A coverage statement referring to
“everything of this kind” plus a correction could assert a total even when
no source named the requested unit. Two exhaustive groups of sizes one
and five with unspecified overlap could coexist with an accepted total of
25. A positive union test alone cannot catch inconsistent premises.

## Remaining P0 work

All [nine requirements](../../../PRD.md#evaluating-answer-reliability) retain
priority 100/100. The implementation exercises each one, with these limits:

| Requirement | Current check | What keeps the general requirement open |
|---|---|---|
| Question understanding | Request type, named choices, scope, units and two-part questions | New phrasings and additional requested fields can cause refusal. |
| Association | Named departure records include the printed clock, qualification, resolved clock and source. | Single-word identifiers cannot resolve aliases or arbitrary references. |
| Reconciliation | Correct a particular clock, supersede an inventory or user assignment, preserve conflict. | No general source-authority or time model. |
| Composition | Compare times and join routes; test parity, conversion and set operations separately. | The operation must be selected by a recognized question. |
| Uncertainty | Separate missing, unknown, tie, conflict and incomplete retrieval; retain a known subgroup or selected bus. | Some conflicting premises may still imply the same conclusion. The checker can withhold it. |
| Independent verification | Derive the result before generation without seeing a draft. | The reader and renderer share one interpretation. A mistaken interpretation can survive comparison. |
| Memory and retrieval | Check included user statements against documents and reject potentially relevant omissions. | Trial 1 needed every document in the prompt. The follow-up still requires every indexed passage to fit in a single bounded snapshot. |
| Answer integrity | Compare the entire answer through EOG; test incorrect openings, additions, truncation and cancellation. | Even correct paraphrases can be replaced. |
| Delivery | Preserve the original in shadow mode. In strict mode, send the checked text once and persist that text. | Buffering delays first text. Declining all unverified answers loses useful responses. |

## Reproduction

See the [frozen protocol](PROTOCOL.md) and [commands](REPRODUCE.md).
