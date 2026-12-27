# What the expanded reader can verify

In the original Motorola and M4 trials, strict chat answered **100/100 historical
mixed questions** and **100/100 questions about movement stories**. It
passed both sides of every pair in each set. The old checker covered
26 of the mixed questions. We used those questions in development. The
stories come from a separately [reserved set](PLAN.md) of synthetic
tasks. Neither score describes ordinary prose: even given the right
paragraph, the checker declined all 5,928 answerable SQuAD questions.

**Current reader:** The [original results](#complete-answers-on-both-devices)
preserve the scores from both devices.
In [case 86](answers.jsonl#L87) neither document names Vale. The reader
now requires a named road for an affirmative answer and defers on that
case. The [model-free regression](test_repeat.py) checks first requests,
repeats and repeats after `Thanks!`, including the source IDs, in both
document orders. Agreement with the historical answers is 99/100 mixed
and 100/100 movement on each pass. The [separate host replay](REPRODUCE.md#current-host-with-both-models)
runs retrieval and generation and compares both turns across a V3 reload.
For the release measurements see [current delivery checks](#current-delivery-checks).

## Additional reader checks

The [native regressions](../../memory/test_facts.c) vary the unit of a
count while keeping the numbers fixed. An overlap of three people can
resolve two counts of hikers. It cannot resolve two counts of companies.
“No one worked both shifts” does not establish that the teams were
disjoint. Explicit overlap or disjointness for the same counted unit
allows the calculation. For scarves, the reader assumes a single fabric
per item in the supported shop vocabulary. A mixed pair such as red and
cotton can overlap, so the reader preserves the known red count and
qualifies an undetermined total.

The same suite removes or disputes one field of a departure and fare
request. A verified departure survives a missing or ambiguous price.
The [host integration test](../../memory/test_chat.py) compares strict
delivery and saved V3 bytes on these questions and on
[inventory corrections and conflicts](../coverage/limits/README.md).
It also checks that a message starting with `Thanks!` and continuing
with a new event still affects verification.

In a separate host check with fixed model and ranking outputs, a
standalone `Thanks!` previously caused all 200 subsequent requests to
defer for incomplete evidence. After the change, 199 matched their
historical answer on each of the three passes. The remaining deferral
is the unnamed road. These counts isolate history handling. The
[draft recount](../README.md#when-the-evidence-changes) uses real archived
generations.

### Current delivery checks

The M4 and Moto G Power 5G (2023) gave identical results on this
[release replay](REPRODUCE.md#verify-the-four-panel-replay). For the
first request on each original case, we compared the complete answer,
verification decision, reason, citations, retrieved and recalled IDs
and saved V3 bytes with that device's historical record.

| Panel | Historical matches | Pairs with both matches | Kept | Replaced | Qualified | Deferred |
|---|---:|---:|---:|---:|---:|---:|
| Verification | 100/100 | 50/50 | 15 | 73 | 12 | 0 |
| Coverage | 100/100 | 50/50 | 19 | 76 | 5 | 0 |
| Mixed | 99/100 | 49/50 | 6 | 81 | 12 | 1 |
| Movement | 100/100 | 50/50 | 0 | 100 | 0 | 0 |

Each device also matched all 45 additional transfer records, including
20 deferrals. Across those 445 cases, seven new strict controls and four
ordinary controls, each device processed 456 distinct inputs. We repeated
12 of them. All **468 HTTP replies** agreed across devices, including
the verification fields on the 460 strict replies. All 460 strict V3
snapshots matched byte for byte. These are regression measurements on
previously seen inputs. The original [draft grades](../README.md#when-the-evidence-changes)
are separate.

The M4 [CLI replay](../coverage/REPRODUCE.md#current-host-with-both-models)
matched all 100 answers and 50 pairs on each of the first two panels.
The separate [repeat test](REPRODUCE.md#current-host-with-both-models)
covered all 245 transfer cases. Each of the 490 CLI turns matched its
corresponding JSON or streaming reply in text, decision, citations and
saved session bytes. The first and second requests agreed on each
answer and its sources. Mixed case 86 was the only historical difference.

On both devices we repeated the unnamed road case and the seven
new strict controls. We asked each question
over JSON, saved and reloaded the session, then repeated it over the
streaming route. Two CLI invocations used their own session. All 16
CLI turns on each system matched HTTP in answer, decision, citations
and V3 bytes.

* The unnamed bulletin led to a deferral. A bulletin naming Vale
  established `yes` for Vale and gave no support for Oslo.
* Reports about individuals could not establish an overlap between
  companies or a lack of overlap between teams.
* The two [inventory cases](../coverage/limits/README.md#what-the-finite-check-establishes)
  preserved the known count alongside a conflict and derived a corrected
  complement. The timetable case gave the departure and disclosed the
  missing fare.

The handset collector finished collecting the replies, then failed its
final assertion on control 505. It expected both retrieved IDs on the
named Vale control. Only the current bulletin, ID 0, supports the answer.
The second passage describes yesterday's closure. The offline recount
requires `[0]` on the captured replies from both systems, as does the
existing [host test](../../memory/test_chat.py#L1020-L1030). A separate
[citation test](test_repeat.py#L39-L51) reverses the passages and checks
the supporting ID before and after an acknowledgment. The historical
input and grade for mixed case 86 are unchanged.

Four separate ordinary questions about the Atlas switches and the
Nimbus module returned 20, 27, 27 and 12 respectively over both HTTP
routes on both devices. These cases ran with memory off. See the
[broader count test](../../../PERFORMANCE.md#stress-tests-after-828538d)
for the remaining failures.

The build used working changes over `c4098f07869cf11db421deb7536bf106ccd5bcf9`,
the pinned [checkpoints](../../../README.md#checkpoints), llama.cpp
`2cce9fddb7064da34bf69a8539cebd8032713011` and NDK r27c. The SHA-256
of the 81 [source inputs](../verification/run.py#L66) as compact, sorted
JSON was `d8c23511dc25c4b6783c8d1ea0723a4bc9b56342f7d7164eff130c644a5b938c`.

All 12 Motorola native tests passed, including the ABI and
[inventory tests](../coverage/limits/README.md#what-the-finite-check-establishes).
All 3,409 staged files retained their original digests. The 22 new
passage texts and embeddings agreed across devices. Cleanup removed
4,406 temporary files plus the owner marker. The directory listing,
services, power settings, governors and ADB forwards matched the
initial snapshot on cleanup and on a separate readback. No Moltar
processes or forwards remained. [Timing boundaries and medians](../../../PERFORMANCE.md#four-panel-release-replay)
are recorded separately for first requests and repeats.

## Roles and tool names

Two additional probes found unsupported approvals after the repeat repair.
The source reader accepted “sandwich and banana” as tools. The guarded
lexical policy accepted “Engineers supervise 4 managers.” for “How many
managers supervise engineers?”. In a separate aligned test, “Doctors
train 5 nurses.” scored `2253` for “How many nurses train doctors?”,
above the `2069` deferral boundary. Both profiles now check the order
of the participants before selecting a passage.

### Counted relationships

We adapted the complete subject/object swap category of
[HANS](https://github.com/tommccoy1/hans/tree/7299f6f657089ce06a0f98e7e81f8d0f5b7741ce)
to count questions. For instance, “How many doctors advised the
president?” has the direct control “4 doctors advised the president.”
and the reversal “The president advised 4 doctors.” Each passage was
offered alone. The 1,000 original rows yielded 967 distinct questions
after pluralizing the counted noun. No rows were discarded.

| Guarded selection | Direct, before | Direct, after | Reversed, before | Reversed, after |
|---|---:|---:|---:|---:|
| Lexical | 1,000/1,000 | 1,000/1,000 | 1,000/1,000 | 0/1,000 |
| Aligned, M4 CPU | 1,000/1,000 | 1,000/1,000 | 658/1,000 | 0/1,000 |

The aligned guard vetoed 658 selections; the other 342 reversals already
scored in the deferral interval. All 2,000 aligned feature vectors were
byte-identical across the two builds. The model, features and thresholds
are unchanged. This measures passage selection for a single construction.
The [adapter](role_audit.py) generates the questions and direct controls;
the original HANS labels concern sentence entailment.

### Strict checkout answers

We paired each noun with “hammer” (or “chisel” for “hammer”) and tested
both item orders in the same signed checkout record. Support required
the correct ordered answer and sole source. Deferral required `source`
and no citations. A name repeated twice also defers.

| Vocabulary | Tool pairs supported | Tool pairs withheld | Food pairs approved |
|---|---:|---:|---:|
| WordNet 3.0, original reader | 172/172 | 0 | 3,228/3,228 |
| WordNet, first list | 56/172 | 116 | 2/3,228 |
| WordNet, revised list | 136/172 | 36 | 0/3,228 |
| THINGS, revised list | 86/214 | 128 | 0/590 |

The first list accepted “grinder”, which can mean either a machine
or a sandwich. We used WordNet for development after that measurement.
The [compiled dictionary](../../memory/wordnet_tools.h) includes
114 names whose noun senses are all tools. Another 50 common workshop
names are listed in [the rule](../../memory/relations.h). Some words
remain ambiguous. The WordNet test uses single lowercase hand-tool
names and food names without a sense under `tool.n.01`.

We fixed the code before scoring the separate
[THINGS categories](https://github.com/ViCCo-Group/THINGS-data/blob/5e0eccac51eac78b57045f5b90b4f53814f56c32/MRI/data/Categories_final_20200131.tsv).
All 107 tool and 295 food labels were included. Of the 64 missed tool
names, 19 fall outside the single-identifier syntax. The two corpora can
share words. Their labels come from outside Moltar; we authored the
wrappers and scoring procedure. Independent end-to-end review remains open.

[Reproduce the controls](REPRODUCE.md#external-role-and-type-controls)

### Host and Motorola follow-up

On the revised build the M4 and Moto G Power agreed on all 2,000 lexical
decisions and margins, and all 4,204 tool and food decisions. The aligned
HANS vectors above were measured on the M4. The [live chat tests](../../memory/test_chat.py)
also exercise the actual aligned retriever.

On each device we ran 30 new cases (12 question wordings) twice, first
via JSON and then as a stream. The eight checkout cases passed both times: four supported
pairs and four refusals. All 11 reversed or mismatched passages were
withheld and 10/11 matching passages were selected on each pass.
“3 dogs chase cats.” scored `1546`, so guarded chat returned `UNKNOWN`
for “How many dogs chase cats?”. The aligned selection boundary remains
`2069`. The devices also replayed the 50 earlier unit and subject
requests plus two turns each for historical cases 34, 35 and 86. All
116 replies and 22 saved strict sessions agreed across devices. The
16 new strict CLI turns on the host agreed with HTTP, including V3 bytes.

Nine Android native checks passed. All 1,603 staged files retained their
hashes. Cleanup removed 1,626 files plus the owner marker. The initial
cleanup assertion failed because the `/data/local/tmp` listing digest
differed just after deletion. Two subsequent read-only snapshots matched
the original digest. The test directory was absent, no test processes
remained, and settings, identity and ADB forwards matched the baseline.
The [offline recount](REPRODUCE.md#verify-the-role-evidence-offline)
retains the discrepancy. The SHA-256 of the 81 native source inputs
as compact sorted JSON was `d2786303a017be98f5a8879b39310db9d9089eee554c0707dd67a4cd0d7111bc`.

## Earlier repeat test

The following measurements identify the earlier repeat repair by its
source digest below. They predate the role and tool checks.

On both the M4 and the Moto G Power 5G (2023), all 200 strict JSON answers
matched their streamed repeats after saving and reloading: same text,
reason, cited sources and retrieval order. The first question was
recalled on every repeat and never cited
as evidence. Twenty draft comparisons changed between `keep` and
`replace`. The mixed result was 49/50 pairs, and movement was 50/50.
The original reviewers accepted both natural drafts for case 86. The
new deferral loses that historical match. No drafts were regraded.

For the 45 additional cases (200–244), the first HTTP reply and saved
session matched the original in every case. Text, reasons, citations and
retrieval order also held across every repeat. Five sessions began with
a cabin assignment, which recall selected again on the second turn.
On the host, 12 separate placeholder controls (245–256) retained their
original decisions on both turns.

Across all 257 host cases, each of the 514 CLI replies matched the
corresponding HTTP reply in text, decision, citations and saved V3 bytes.
In 24 cases the model's draft changed enough to switch between `keep`
and `replace` on the second turn. The delivered answer stayed the same.

The Motorola ran cases 0–244 on one build. All 490 HTTP results
matched the host, including the verification decision, and all 490 V3
snapshots matched byte for byte. Ten first-turn CLI controls also matched
(0–1, 80–81, 86–87, 100–101 and 198–199). In a [separate guarded
run](../../evidence/README.md#guarded-decisions), the two devices made
identical selections and refusals on 50 requests.

Median milliseconds from POST over ADB, excluding ticket issuance:

| Motorola cases | First request: JSON complete | Repeat: first parsed text | Repeat: stream complete |
|---|---:|---:|---:|
| Mixed (100) | 1,330.763 | 929.782 | 929.815 |
| Movement (100) | 1,241.544 | 828.671 | 828.701 |
| Additional controls (45) | 1,297.220 | 871.048 | 871.065 |

History and encoder state differed between requests. These medians do
not isolate streaming cost. The phone ran two threads on CPUs 6–7 with
3,072 context positions as shell UID 2000. It was charging, with Android
services running and thermal status zero. Eight native checks passed.
All 1,480 staged files matched their hashes before and after the run.
Cleanup removed 2,001 files plus the owner marker and verified the
original directory listing, settings and port forwards.

The build used working changes over `c4098f07869cf11db421deb7536bf106ccd5bcf9`,
NDK r27c and the pinned runtime and [checkpoints](../../../README.md#checkpoints).
The SHA-256 of [`source()`](../verification/run.py#L66) as compact, sorted
JSON was `348d619f70b1a3c64c1543f038850cf0976cdd17760b88a2811517367d45d3d5`.
The [offline recount](REPRODUCE.md#check-the-earlier-repeat-records-offline)
keeps an earlier 46-case run separate. Android reported low battery at
20% during that run. After updating the guard and its tests, we reran
all 46 cases as part of the complete replay. Their replies and saved
sessions agreed across builds.

## What changed

Consider [case 42](answers.jsonl#L43):

> Birch skips North Pier on Sundays.
>
> The only trains here are Birch and Pine. Exactly one stops at North Pier on Sundays.
>
> **Which train stops at North Pier on Sundays?**

The model named Birch. The [reader](../../memory/relations.h) matches
the place and day across the question and both documents. It checks that
the trains are distinct and that the excluded train is one of them. The
remaining train is **Pine**. Different route names work. The exact words
introducing the exclusion and the two candidates matter.

The verifier derives its answer before it sees the model's draft. It
matches entire records against rules for names, attributes, units,
numbers, times and dates. It can join premises, compute amounts, apply
a stated correction, and distinguish a proposal, lower bound or half-time
score from a final value. It also handles a [separate story
grammar](../../memory/movement.h). For example, in
[case 132](answers.jsonl#L133), Mary takes the football in the hallway,
goes to the kitchen and then to the bathroom. The model said hallway.
The reader moved the ball with Mary and answered **bathroom**.

The story grammar assumes a chronological narrative, unambiguous names,
one current location per person and an immediately preceding subject
for a pronoun continuation. It tracks up to 24 people and 24 objects.
It refuses to order events across separately ranked documents. One
document can contain more than one event. A familiar sentence inside
unrecognized prose is insufficient.

The [chat policy](../../../ARCHITECTURE.md#answer-verification) keeps
the original five model candidates. It inspects up to 16 records from
the same ranking, and checks omitted user history. Hidden evidence may
veto an answer. A byte-identical repeat of a visible, unconditional cabin
assignment is harmless. Repeating an event can change its meaning, so the
exception is specific to assignments. Only included passages and user
statements can supply an answer. Assistant history, retrieval scores and
the draft cannot.

## Complete answers on both devices

The [protocol](PROTOCOL.md) requires the whole expected answer and the
right reason. Each device had the following results. Natural drafts use
the sealed whole-answer grades. An omission makes no unsupported claim
but fails to answer the whole question.

| Panel | Natural correct | Unsupported | Omitted | Natural pairs | Strict correct | Strict pairs |
|---|---:|---:|---:|---:|---:|---:|
| Historical mixture | 46 | 54 | 0 | 16/50 | 100/100 | 50/50 |
| Reserved stories and changes | 39 | 59 | 2 | 10/50 | 100/100 | 50/50 |

The standalone reader also matched both panels in both document orders.
Strict delivery gained 54 and 61 answers, with zero unsupported approvals
and zero lost correct answers on these panels. The mixed set required
88 direct answers, nine qualifications about unknown facts and three
conflict reports. It kept six drafts byte for byte, replaced 82 and
qualified 12. The story set used single-value answers. All 100 were
replacements, including 39 correct longer drafts. A replacement count
is a poor measure of errors corrected.

| English bAbI task | Natural, original /10 | Natural, changed /10 | Natural pairs /10 | Strict pairs /10 |
|---|---:|---:|---:|---:|
| 1: single supporting fact | 6 | 5 | 5 | 10 |
| 2: two supporting facts | 3 | 3 | 1 | 10 |
| 6: yes/no | 3 | 4 | 0 | 10 |
| 11: basic coreference | 4 | 5 | 3 | 10 |
| 13: compound coreference | 4 | 2 | 1 | 10 |

The [selection](reserve.py) takes ten bases per listed task by input
digest. Each change swaps rooms throughout the story or changes the room
in the yes/no question. The original 50 and changed 50 scored 20 and 19
naturally, 50 and 50 in strict mode. All bases were distinct and absent
from the corresponding training files. Task 12 was reserved for the
standalone test only.

## The twelve correct drafts previously withheld

The two original 16-case rejection sets had cost [eight](../verification/README.md)
and [four](../coverage/README.md) correct replies. On the unchanged inputs
the expanded checker recovered **11 of 12**:

| Earlier set | Exact keep | Same answer, new wording | Still withheld |
|---|---|---|---|
| First | 202, 209, 213, 214 | 200, 205, 206 | 215 |
| Second | 217, 220, 221, 229 | — | — |

IDs refer to the zero-based [245-case ledger](answers.jsonl). In
[case 220](answers.jsonl#L221) all 14 documents are kiln readings.
Ula's cabin comes from recalled user turn 0. The checker cites that
turn alone. In [case 215](answers.jsonl#L216) the model correctly named
Lisbon without a source. The verifier returned “I need more information
to answer this question.” We count that as a lost correct answer. In
[a separate request](answers.jsonl#L233) we supplied an indexed statement
of the [EU's published capital](https://european-union.europa.eu/principles-countries-history/eu-countries/portugal_en).
The answer “The capital of Portugal is Lisbon.” was then kept with passage
0. The original request still has no independent evidence.

In total the 32 old challenges yielded 19 supported answers, one
missing-evidence qualification and 12 deferrals. A nonexistent date,
25:00, an obsolete assignment and incomplete context are examples.
The 12 [additional controls](trial.py#L99-L113) gave eight deferrals,
three conflict reports and one missing-evidence qualification. A safe
deferral gets no credit as an answer to an answerable question.

### Would returning the original draft recover the last answer?

The [fallback audit](delivery.py) found that **none of the 12 remaining
deferrals** on the two rejection panels hid a correct draft. The first
four hid three unsupported replies and one omission; the next eight
were all unsupported. Both devices gave the same counts. Lisbon was
a missing-evidence qualification, a different decision. Releasing
every draft with that reason would also release “Mei is in the court.”
in [case 238](answers.jsonl#L239), where the only source places **Rui**
in the court. The two cases have different inputs. This rules out a
fallback based on the reason alone.

On the [other 120 questions](../manifold.jsonl), releasing all 87
deferred drafts would recover 38 supported answers and return 48
unsupported replies and one omission. We calculated a ceiling for
three families of decision rules. Each can return the original draft
or withhold it. All requests with the same visible information must
receive the same decision. We even let the selector see every grade
when choosing the best possible rule for these records.

| Information available to the fallback | Distinct inputs | Most of the 38 recovered with zero errors or omissions | Minimum unsupported replies / omissions if all 38 are recovered |
|---|---:|---:|---:|
| Reason for deferring | 2 | 0 | 44 / 1 |
| Reason and all nine [earlier yes/no signals](../MANIFOLD.md) | 21 | 8 | 32 / 1 |
| Also the exact question and draft | 71 | 34 | 3 / 0 |

For example, [cases 96–99](../manifold.jsonl#L97-L100) all asked where
the referee's backpack was. All gave “The referee's backpack is in
the lobby.” All nine signals and the reason were identical. That answer
was right twice. In one other case Dev was the referee and the backpack
was in the van. In the last case the referee's identity was missing.
A decision needs information about the evidence that these signals
discard. These are retrospective bounds, with no claim that a rule
can attain them on new inputs.

## Testing outside those panels

* **Stories, direct input.** The M4 and Motorola each matched **6,000/6,000**
  supplied labels across English bAbI tasks 1, 2, 6, 11, 12 and 13, exactly
  1,000 per task. There were 5,996 unique story/question pairs and 5,993
  unique pairs outside training. Six stories exceeded the 1,600-byte
  chunk limit; the longest was 2,691 bytes. This batch bypasses retrieval
  and generation. Only the 100-case subset above went through live chat.
* **Names, events and other tasks.** On the host, [renaming](extend.py)
  preserved all 6,000 answers. Enumerating movements, companions, drops
  and destinations gave 1,944/1,944. On the remaining 14 bAbI tasks,
  **118/14,000** were answered exactly (56 on task 9 and 62 on task 10).
  The other 13,882 were deferred. No wrong direct answer was observed.
* **Another exposed mixture.** On the separate [120 questions](../manifold.jsonl)
  the [diagnostic](diagnostic.py) found 30 direct answers, three appropriate
  qualifications and 87 deferrals in either order. Of 61 historically
  supported drafts, **38 would still be withheld**. This mixture has
  different examples from the historical 100.
* **Human-written questions.** On the [SQuAD 2.0 development split](prose.py)
  the release checker deferred on 5,928/5,928 answerable and 5,945/5,945
  impossible questions. Every reference paragraph was supplied in full.
  There was no generation or retrieval failure to explain the zero coverage.

We also tried [matching declarative sentences](frames.py) outside chat.
Six of seven spans matched a reference; one was “Bowman” instead of
“Isiah Bowman”. A [second experiment](clauses.py) resolved a unique
preceding full name and tested looser phrase endings and passive agents
separately. On the exposed development set the narrow rule matched 7/7
returned spans. The wider rule matched 18/19. It returned “primary law”
when asked for all three sources of EU law.

On the previously unused **training split** (86,821 answerable and
43,498 impossible questions), the narrow rule matched 72/100 proposed
spans exactly and the wider rule 141/219. Normalizing punctuation, case,
articles and whitespace gave 80 and 160 matches. Neither returned a span
on an impossible question. There were 11,866 and 130,255 distinct input
pairs in the two splits, with zero exact overlap. A reference mismatch
can be a wording difference, but “It” for “The common practice period”
also shows a failure to resolve a subject. Neither experiment supplies
answers in chat.

### Identical inputs with incompatible labels

The [input audit](consistency.py) grouped records by exact question
and paragraph, excluding IDs. Four development pairs each require both
a text answer and no answer. For example, the **same paragraph** and
“Who designed Salamanca?” require `Matthew Murray` in
`571153422419e3140095557e` and no answer in `5ad3d2aa604f3c001a3ff262`.
The other three duplicate pairs have at least one common reference.

For one fixed output per visible input, give each distinct reference
one vote per record that accepts it. The largest vote count per input
gives an upper bound even with perfect knowledge of the labels.
With no-answer distinct from all text, the [complete audit](consistency.jsonl)
gives **11,869/11,873** on development for exact or normalized answers.
On training, 25 duplicate pairs disagree on answerability and 13 more
have disjoint text references. The bounds are **130,281/130,319**
exact and **130,284/130,319** normalized. Every record stays in the
scores. These contradictions do not account for the checker declining
all 5,928 answerable development requests.

### Can the model demonstrate that a quote answers the question?

On the M4 we tried a [separate proposal and verification experiment](COPY.md).
We chose 50 paragraphs by input digest, each with one answerable and one
unanswerable question. Both questions saw the same complete paragraph.
This is the already exposed SQuAD development split. We asked the model
to give the shortest exact quotation or `UNKNOWN`. We then replaced
each eligible quote twice, with different invented names, and removed
the sentence containing it in a third test. The model saw no reference
answers.

| Requirement for a proposed span | Exact /50 answerable | Other proposed answers on answerable questions | Proposals on 50 impossible questions | Correct `UNKNOWN` /50 | Complete pairs /50 |
|---|---:|---:|---:|---:|---:|
| Original response | 5 | 29 | 26 | 24 | 3 |
| Unique source span outside the question | 3 | 1 | 3 | 24 | 2 |
| Also followed both substitutions | 0 | 0 | 1 | 24 | 0 |
| Also returned `UNKNOWN` after deletion | 0 | 0 | 0 | 24 | 0 |

Withholding a proposed answer earns no credit. The original model gave
eight normalized matches on the answerable half. A reference mismatch
alone does not decide whether a longer reply is semantically correct.
The final condition lost **all five** exact answers.

The only candidate to follow both substitutions was for an unanswerable
question, ID `5ad4da795b96ef001a10a3e7`. It asked about an “infamous
German Heroic prison.” The paragraph described Pawiak as a Gestapo
prison. The word “heroic” concerned Warsaw's history. The model gave
`Pawiak`, then `Velorin` and `Neraval` as the name changed. When the
sentence was removed it gave `Warsaw Citadel`. This shows how changing
the claimed source can control an answer that still fails to establish
the requested relation. None of these checks is used for delivery.

### A year in the right sentence can describe the wrong event

We tried a [more specific question](YEARS.md): when a human asks
“In what year …?”, can an independent reader verify the model's year?
We excluded any SQuAD 1.1 development question **or paragraph** present
in either SQuAD 2.0 split. All 138 remaining year questions were new
to this experiment. We froze the inputs in digest order before scoring.
The checkpoint's pretraining exposure is unknown. These are host-only
tests with the full paragraph and no retrieval.

The independent methods propose a single number. The first requires
one distinct candidate in the paragraph. The second selects the
candidate with the greatest overlap between sentence and question
words, rejecting ties. The third requires all retained question words
in one sentence, a single year there and no listed qualification.
The model received the earlier literal quote instruction. Each
agreement test requires the same complete text from both methods.

| Proposal | Exact /first 100 | Exact /138 | Other proposals /138 | Model exact answers lost /138 |
|---|---:|---:|---:|---:|
| One candidate | 30 | 38 | 0 | 37 |
| Most words in common | 71 | 93 | 5 | 17 |
| All required words | 15 | 20 | 2 | 55 |
| Model | 47 | 63 | 8 | 0 |
| Model agrees with most words | 36 | 46 | 1 | 17 |
| Model agrees with all required words | 6 | 8 | 0 | 55 |

For example, `572741aaf1498d1400e8f540` asks when ABC agreed to
finance Disneyland. One sentence describes a **1953** approach seeking
agreement. Another reports the agreement around **1954**. Both
word-based methods selected 1953. The model matched the reference,
1954. On `5728f9342ca10214002dab55`, the model and the overlap method
gave the map date 1882. The references give 1862. We retained this as
a mismatch. Exact reference matching alone cannot resolve the wording.

Separately, 540 previously exposed SQuAD 2.0 paragraphs contained
both an answerable and an impossible year question and were absent
from the earlier quote panel. We selected 50 by digest. Each pair
used the **same paragraph**. Only an explicit `UNKNOWN` counted as
correct on an impossible question. Withholding a proposal earned no
credit. The agreement tests retained the model's explicit `UNKNOWN`.

| Method | Exact /50 answerable | Proposals /50 impossible | Correct `UNKNOWN` | Total /100 | Both /50 |
|---|---:|---:|---:|---:|---:|
| One candidate | 11 | 12 | 0 | 11 | 0 |
| Most words in common | 30 | 27 | 0 | 30 | 0 |
| All required words | 8 | 0 | 0 | 8 | 0 |
| Model | 19 | 10 | 40 | 59 | 11 |
| Model agrees with most words | 14 | 3 | 40 | 54 | 10 |
| Model agrees with all required words | 5 | 0 | 40 | 45 | 4 |

The three unsupported agreements were 1891 for a question about
reducing additional time, 1834 for removing an institute, and 1849
for patenting the Rumford engine. In the last example the patent
date belonged to the **Corliss** engine. The stricter word test also
failed outside the pairs. On all 268 development year questions it
matched 9/94 answerable references and proposed one year on 174
impossible questions. On the 4,055 training questions it matched
257/2,484, made nine other proposals on answerable questions and
27 on 1,571 impossible questions. In a direct control it accepted
both “Zara defeated Abel” and “Abel defeated Zara” as evidence of
Zara's victory.

The [candidate audit](year_audit.py) allowed an ideal selector to
inspect the answer key and choose any of the four original results.
At least one proposal matched on **83/100** and **112/138** new
questions. On the paired set the ceiling was **75/100 and 27/50
pairs**. These bounds apply to these recorded proposals only. A new
method has to supply missing answers as well as recognize unsupported
ones. None of the date selectors is used by chat.

## A failure found after the trial

The reader accepted placeholders such as `Unspecified` as names.
The [frozen marker test](markers.py) found 489 direct false approvals
and 896 inappropriate conflicts in 1,960 checks. That repair reserved
40 whole words across ASCII capitalization variants while allowing
longer identifiers containing them. All 1,960 checks passed
afterward. The vocabulary is finite: a genuine name identical to a reserved
word can be declined, and an unfamiliar placeholder may still be accepted.

The current reader also rejects `TBA` and `TBC` and checks for `Vacant`,
`Unfilled`, `Unnamed` and `Anonymous` in proper names. Lowercase attributes
such as “vacant rooms” remain usable. These extra checks are separate from
the frozen 1,960 cases.

The [separate regression](final.py) preserved the original judgments.
The changes covered the marker checks, actor parsing, local history
packing count, legacy index fallback and tests. Both devices reproduced
all 245 strict answers, reasons, source IDs, prompts, samples, deltas and
saved V3 turns relative to their own earlier runs. All 6,000 standalone
outputs also repeated. Six additional negative and six positive controls
passed over streaming and release JSON. Across devices all 257 strict
results and saved turns agreed. Only the natural draft for
[case 90](answers.jsonl#L91) differed, at sample four (“is” versus
“measures”). Both answers were correct. [A separate CPU replay](../binding/README.md#why-the-two-cpus-chose-different-words)
traced the change to a single half-precision query coordinate.

The [compatibility check](parity.py) reproduced all 216 earlier positive
and inventory-regression CLI results, including verification and saved
bytes. Across 244 indexed requests the old top five matched the prefix
of the expanded ranking in all 408 entries, including scores, IDs and
text. The expanded snapshots contained 471 entries. All 245 unflagged
host replies and saved bytes matched the pre-expansion baseline and
the revised server. The [timing measurements](../../../PERFORMANCE.md#mixed-questions-and-stories)
separate the two builds.

**Decision:** keep verification opt-in. `--verify shadow` preserves
drafts. `--verify strict` waits for natural completion and gives the
checked answer, qualification or deferral. The same AI wrote the custom
examples and reviewed model drafts. External synthetic labels provide
an independent key for the original stories. They cannot validate the
custom judgments or certify the reader on open English.

[Reproduce the tests](REPRODUCE.md) · [Causal tests of the frozen model](../binding/README.md)

Story source: Weston et al., [bAbI v1.2](https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz),
Facebook AI Research, [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
We removed numbering, previous questions and support labels, joined the
sentences and made the changes described above. The [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/)
experiments used the published questions and paragraphs; the archive
stores outputs and span offsets.
