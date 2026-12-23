# Cog to Cogs: when a changed score means a better answer

**A score change can reveal a distinction that the model's answer hides. It can also point in the wrong direction.** We found both behaviors in the same frozen LFM2-350M checkpoint, with both pieces of evidence in the prompt. The experiment that separated them was to change one fact with a known consequence and check which alternative gained ground.

## Two examples

**The date.** The tour uses English on odd dates and Welsh on even dates. Ask about [06 July](july/july.jsonl#L15) and [07 July](july/july.jsonl#L16) separately. The model calls both odd and picks English for both tours. But on the direct parity question, its score for even relative to odd is higher on the 6th. Given the knowledge that adjacent days have opposite parity, a comparison can assign both correctly.

**The departure.** K leaves at 09:15. M moves from 09:05 to 09:25. The model starts both answers with K. With the routes listed before the schedule, K's relative score **falls** when K becomes the earlier bus. Asking “K or M?” and “M or K?” produces the same mistaken direction. Put the schedule first and both comparisons now work. All eight first words are still K. [Full example and scores](orientation/README.md#a-change-in-passage-order-reverses-the-result).

| Same comparison rule, different questions | Correct pairs | Reversed pairs | Withheld | What was known in advance |
|---|---:|---:|---:|---|
| [June: even or odd?](june/README.md) | 116 | 0 | 0 | Adjacent dates, counted after inspecting the full month |
| [June: odd or even?](orientation/README.md) | 115 | 1 | 0 | Same sources, opposite option order |
| [July: even or odd?](july/README.md) | 125 | 0 | 3 | Direction and scoring rule fixed before 288 new requests |
| [Buses: K or M first?](orientation/README.md) | 3 | 13 | 0 | Earlier answers and grades known; first-position scores newly measured |
| [Buses: M or K first?](orientation/README.md) | 10 | 6 | 0 | Same schedules, opposite option order |

These related comparisons reuse dates, schedules and prompts. They do not measure how often a real request will fail. The July test required every pair to succeed. Two model replies used different wording, which made the score unavailable for three pairs. The bus test required both question orders to succeed on every schedule pair. They agreed on five pairs, four of them inverted. **Neither test justified deploying the comparison.**

## Trace the failure

1. **Evidence and recall.** A retrieved value can concern the wrong object, time or role. A [proposed fee](MANIFOLD_RESULTS.md#the-counterexample) survived every tested approval check. On the [cabin control](NATURAL_RESULTS.md#when-unrelated-documents-compete-with-memory), recall returned the right source for every query. With unrelated retrieval, the natural-history condition fell from the earlier 15/16 correct names to 13/16. Without retrieval it scored 16/16.
2. **Transmission.** A single changed date or minute changed later activations and the final vocabulary scores. The [attention experiments](bedrock/README.md#how-the-changes-travel) traced how information reached that position. Every June date still produced the same answer in the original wording. Every non-tied departure minute also produced one invariant answer.
3. **Earlier output.** The model sometimes restated the entire correct rule and then contradicted it. In an [offline intervention](slots/README.md), exchanging the earlier names could change the conclusion. Adding a third language raised its score in every single-slot comparison and never made it win. One artificial history that worked for two dates got only 11 of the other 28 right.
4. **Arithmetic and selection.** Across the [recorded calculations for studies 11–18](orientation/REPRODUCE.md), 969 distinct natural prompts and 1,189 distinct prompt-and-prefix inputs were checked separately. The scalar calculation reproduced all 77,922,304 vocabulary scores at those positions. Using the original final activation and the same stored weights in binary64 changed ten winning IDs. The exact two-option checks trace those changes to Q8_K encoding of the activation. The bus test also showed eight changes to pair direction with unchanged winning IDs on those pairs. [The earlier interventions](BEDROCK_RESULTS.md) distinguish an addition's direct contribution from the effect of removing it and recomputing downstream.
5. **Truth and commitment.** A good first word can be followed by an unsupported assertion. The natural July language answers selected the first listed name 144/144 times, yielding 72 correct replies. Applying an external rule to the paired parity scores gave 125 correct names, zero wrong and three withheld on 128 originals. A bounded reader of the literal dates and assignments got all 128 without a model. Those last two results belong to the external procedures.

## What separates copying, comparing and using a fact?

[Varying both times](relations/README.md) let us test the same middle numeral on either side of the decision. The model reported both times correctly on 112/192 schedules. It answered both “first” and “last” correctly on none of those 112. Changing the request from first to last increased K’s score relative to M on **192/192 schedules**, even when M was later. An independent scalar projection matched all 25,165,824 scores at the 384 positions. Encoding the final activation changed 26/128 single-time comparisons. Another 52 pointed the wrong way under both calculations.

Before attention, the [two convolution blocks](relations/INTERVENTIONS.md) let a single edited minute reach only five positions. The vector at the minute itself has access to the current token and four predecessors. The bus label was five or six tokens earlier. Across 32 substitutions per pair, exchanging that vector switched the complete report on 6/6 eligible time questions. It also changed a minute attributed to the **other** bus. All 1,280 single-position exchanges on direct bus questions changed the K-minus-M margin. Only 21 changed the winning ID, all on one question pair.

The [departure-clause recount](relations/COOPERATION.md#which-bus-lost-its-time) found a specific asymmetry. Across 240 resolved setups, the model correctly reported the second listed bus’s time on 240 and the first listed bus’s on 139. In 99 of the 101 failures it reported the second time for both. [Swapping just the two bus labels](relations/INTERVENTIONS.md#what-can-the-five-vectors-tell-us-about-the-bus) left the five internal vectors at and after the second minute byte-identical. On one pair of schedules, the M time answer was identical across this label exchange on 32/32 substitutions; the K time answer changed on all 32. The second minute alone cannot tell us whose time it is.

In the [fresh test](relations/COOPERATION.md), two supported time reports could supply a correct new conclusion that the model did not give directly. Yet reducing the timetable to its inventory of times lost essential evidence. On the phone, identical time replies, routes and time inventories occurred with both a known assignment and an explicitly unknown one. No deterministic decision on those inputs alone can answer both correctly. The [finite bound](relations/COOPERATION.md#the-information-lost-at-the-interface) counts this loss independently of any particular comparison algorithm.

## Which explanations survived the red team?

* **Order of the options.** In [study 25](challenge/MECHANISM.md), switching “first” to “last” raised K relative to M on 64/64 schedules with K offered first. Offering M first reversed the sign on every schedule. This survived exact arithmetic checks. On 39 setups with both time reports correct, the model got both comparison replies right twice with K first, eight times with M first and never with no options. No joint success survived exchanging the times.
* **Position of a departure.** [Moving an irrelevant office time](challenge/POSITION.md) to the end left all 16 second-listed replies unchanged. With three departures, 6/144 middle reports used the final time, while all 144 final reports passed. Reversing the introductory list fixed all six middle errors and cost every first-listed success. Both matching by ordinal position and copying the last clock have counterexamples.
* **Causal claim.** A single edited row again transferred the full reply on 12/12 eligible pairs. In [one excluded pair](challenge/MECHANISM.md#when-two-rows-matter), changing K’s minute changed its reported hour. Either of two rows could disrupt the low answer; restoring both was necessary to recover it from high. The relevant spans were identical to a successful test with the opposite route order. The effect depends on other input to the remaining network.
* **Cooperation.** On the [handset](challenge/README.md), “correct” → “reversed” could preserve both time replies, both direct destination replies and the matching component result. The same four replies even occurred with three incompatible assignments on the host. A verifier that keeps the printed pairings must also keep the qualification governing them.

## Where subject and value meet

The [clock experiments](binding/README.md) distinguish three parts of a
time report. First, exchanging both timetable labels and the next row
after each, following the two initial convolution blocks, reproduced
the complete other answer on 100/100 new prompts per device. That
included all 16 mistakes. Second, the generated letter in `Bus K` feeds
back into the model. Holding the question fixed and changing that input
changed the first clock on 46/64 historical prompts. Transplanting its
[persistent state](binding/STATE.md) at the first common word reproduced
all 86,179,840 later logits across the 128 directions. Third, at the
choice of number, the requested bus and printed labels interacted in
the expected direction at the two [selected heads](binding/PROTOCOL.md).
Transplanting the corresponding two numeral keys moved all 64 margins
toward the other assignment but transferred zero of 20 complete pairs.

We [traced the four early vectors](binding/WRITES.md) by fixing every
key, value and gated convolution input they send to other positions.
On the original 64 prompts, the attention writes alone transferred
36/40 changed answers. Including the convolution inputs transferred
40/40, preserved all 24 unchanged answers and reproduced all 41,943,040
vocabulary scores of the four-vector run. Several combinations moved
the margin on all 64 questions while missing complete answers.

On 46 equal-hour pairs, [the first attention block](binding/README.md#when-does-a-name-first-reach-the-minutes)
carried the changed labels to both minutes. Reproducing both minute
outputs exactly switched only 1/62 naturally changing time reports.
Exchanging everything the six clock positions sent to other positions
across the network transferred 47/62. Changing the rest while holding
those writes fixed transferred 15/62. Eleven directions responded to
either intervention and eleven required both. We can rule out a
mechanism confined to the clock positions on these prompts.

The [route experiment](binding/README.md#what-crosses-the-end-of-the-route-list)
held the timetable fixed. Exchanging just the two route letters changed
24/64 complete replies in the first set and 38/100 in the second.
Supplying the other route order's keys, values and two-position
convolution histories reproduced all 106,758,144 scores, including the
mistakes. At block 5 one query head preferred the matching route letter
in 192/192 and 295/300 comparisons. Exchanging the keys it shares with
another head transferred only 9 and 18 of those changed replies.

[Holding the two positions fixed](binding/README.md#which-head-reads-the-name)
separates the effects of position and identity. At block 5 the two
heads using the same keys favored matching names in 392/392 and 31/392
crossed score comparisons. Restricting the key change to the former
head reproduced 11/13 and 25/29 changes from the full shared-key
experiment. Restricting it to the latter reproduced none. In 20 cases
the prompt-only and decoder-only changes each kept the original answer
but changing both gave a different one.

The [letter read](binding/MENTIONS.md) can find the right bus and favor
the wrong document. All 12 historical errors and eight correct answers
had their largest score on a route letter at block 8 head 12. Forcing
the read to the preferred timetable letter fixed six errors on those
64 prompts. It [broke 47 correct answers](binding/REDIRECT.md) when
there was no route record on 100 later questions. Reordering the
passages also failed: on a further 400 natural prompts both devices
gave the right answers 98, 64, 52 and 98 times in the four conditions.
The independent reader passed all 400. These are fixed-evidence tests.

On [900 further presentations](binding/README.md#which-names-in-the-earlier-list-matter)
the model passed 748 per device. Only 45 of 100 underlying questions
passed all nine ways. With the requested name second in a list of
two timetable buses, it got 67 right. Replacing the first name with
a bus absent from the timetable left 50 right and no complete pairs.
The reader passed 900/900 on each device, citing the timetable alone.

On 800 full-length inputs [block 5, head 2](binding/README.md#does-a-single-earlier-name-determine-the-reported-time)
favored the matching name in all 1,600 comparisons at fixed timetable
positions. Exchanging only the requested name's earlier key reproduced
88 of 232 changes to a complete reply. It gained nine correct answers
and lost 60. The other name's key gained 29 and lost 20. Neither passes
the preservation requirement.

## Cost and delivery

On the shared M4 the two July parity calls together cost a median 286.379 ms in native execution. The median paired increase over one language call was 121.5385 ms. These measurements exclude live retrieval, transport and session finalization.

The [earlier Motorola replication](NATURAL_RESULTS.md#motorola-replication) measured ordinary chat on 12 evidence-backed first turns. Median first streamed text was 1,140.694 ms, complete stream 1,353.571 ms and complete JSON 1,363.487 ms. Median same-request time outside the native call was 2.402 ms for streaming and 2.951 ms for JSON, including forwarding, framing, scheduling and client parsing.

The [32 fixed-evidence handset requests](relations/INTERVENTIONS.md#study-22-physical-motorola) bypassed retrieval. Median first text, complete stream and complete JSON were 538.8595, 668.947792 and 669.521729 ms respectively. The [two time calls](relations/COOPERATION.md#cost) in the later private handset experiment cost a median 1,303.1475385 ms together, with a separate median of 1,154 ns for the field check and comparison. These are different workloads.

The [natural-completion change](NATURAL_RESULTS.md#what-changed-in-generation) removes the response-token setting. The model ends its reply. Exhausting the context or answer store fails the turn without committing a partial response. The tensor interventions, score comparisons and supplied histories remain separate research tools. The new [source reader](verification/README.md) runs only when requested with `--verify shadow` or `--verify strict`.

In [engineering trial 1](verification/README.md#results-on-the-host-and-motorola), the reader alone and strict delivery each matched 100/100 expected results. The Motorola produced 53 supported natural answers. Twelve unsupported replies needed a qualification and 35 other failures needed a new answer. The largest delay to the reader of a reply came from waiting for completion: [median paired first text](../../PERFORMANCE.md#checking-a-complete-answer) moved 179.586667 ms later. This test cannot establish that general conversation benefits: strict deferral withheld eight correct responses on 16 other questions. It also exposed a [retrieval limit](coverage/README.md#why-five-hits-are-insufficient).

In [trial 2](coverage/README.md#results-on-the-host-and-motorola), enlarging the checked snapshot left all 442 original top-five ranking entries intact. The checker could exclude unrelated passages and retain the user's recalled assignment, recovering all 16 cabin answers. It still declined when a matching claim sat just beyond the prompt. On the phone, the model passed 34/100 and strict delivery passed 100/100. The separate rejection set cost four correct drafts. Cases 55, 69 and 71 differed across devices at samples 13, 38 and 4. All six drafts failed, and both systems delivered identical checked results.

The [partial-count regression](coverage/limits/README.md) exposed seven additional misses after the second trial was frozen. A nonempty group sets a lower bound even when its size is absent. Combining that bound with the total and intersection gave the missing conclusions. The revised reader matched a finite enumeration on both platforms. This establishes a property of those inventory forms. It leaves open how to recognize the same constraints in unfamiliar language.

In the [expanded trial](transfer/README.md), strict delivery passed both
100-case panels and all 50 pairs on each device. The original mixture
is exposed development material. The other set used 50 reserved
stories with externally supplied labels and 50 controlled changes.
Eleven of the twelve earlier correct drafts withheld were recovered.
The remaining case was a correct capital with no document or recalled
evidence. Supplying a reference separately established Lisbon. Later
marker testing exposed 489 direct false approvals and 896 inappropriate
conflicts. A separately frozen revision passed those checks and repeated
all 245 earlier results per device. [Timing on the Motorola](../../PERFORMANCE.md#mixed-questions-and-stories)
separates first text, completion, retrieval, checking and transport.

The [ribbon replay](binding/README.md#why-the-two-cpus-chose-different-words)
explains one cross-device difference. At the newline after the second
reference a sine calculation differed by one binary32 step. Exactly
one half-precision query coordinate in block 5 differed. Exchanging
it reproduced every vocabulary score through the fourth sample and the
complete other draft in both directions. The M4 wrote “is” and the
Motorola “measures”. Both gave 9 metres.

We [replayed ten divergent prompts](binding/README.md#which-other-replies-change-with-the-rotation-table)
and reproduced all 20 earlier drafts. Swapping the sine and cosine
tables reproduced 18/20 first differing score distributions and
17/20 complete replies, including both directions of study 24's
first-token disagreement. At fixed Motorola rotations, swapping
the scalar exponential values used by attention reproduced both
boat-count drafts. For the [long science answer](binding/README.md#following-the-science-answer-through-eog)
the initial intervention ended after sample 130 and one reply diverged
again at sample 416. Continuing to natural EOG reproduced both full
answers at those rotations and all vocabulary scores at samples 55,
130 and 416. Matching another CPU's output gives no correctness credit.

The reader still deferred on 87/120 other mixed questions and every
SQuAD development paragraph/question pair. [Returning the original
drafts](transfer/README.md#would-returning-the-original-draft-recover-the-last-answer)
on those 87 requests would recover 38 supported replies and release
48 unsupported replies and one omission. Even a rule selected with
the answer key, using the exact question and draft, the reason and
all nine earlier signals, could retain at most 34 of 38 without errors.

A [model-based test of
quotation](transfer/COPY.md) used two changes of a proposed answer and
deletion of the surrounding sentence. On 50 paragraphs with one
answerable and one unanswerable question each, the only span that
followed both substitutions came from an unanswerable question.
Requiring deletion to induce `UNKNOWN` withheld all five original
exact answers. Source dependence alone does not establish the relation
asked for.

On [100 new human-written year questions](transfer/README.md#a-year-in-the-right-sentence-can-describe-the-wrong-event),
the model matched 47 references. Selecting dates by word overlap
matched 71 and made three other proposals. Even choosing with access
to the references, the four methods together could supply only 83
exact answers. On a separate 50-pair test the model and the overlap
method agreed on three years for impossible questions. A correctly
quoted patent date for the Corliss engine was assigned to the Rumford
engine. These methods failed the delivery requirements.

## What remains open

The [Lincoln Manifold investigation](MANIFOLD.md) separated a diagnostic signal from a rule safe enough to use on an unfamiliar question. We can reject the claim that agreement on a relative score change establishes the right answer. The evidence does not identify an internal operation that compares arbitrary times or applies a rule to a date. We can trace parts of the subject association and the consequences of feeding a generated name back into the decoder. Which circuits explain interference across arbitrary wording, list lengths and qualifications remains open.

The numerical replays used current builds and fixed prompts. They leave the cabin regression and the earlier score differences in other interventions open. The same AI authored and graded the custom fixtures. Separate readers check literal claims, numerical records and counts, and cannot provide independent human review.

[Studies 1–10](README.md) · [Studies 11–16](BEDROCK_RESULTS.md) · [Study 17](july/README.md) · [Study 18](orientation/README.md) · [Studies 19–23](relations/README.md) · [Studies 24–27](challenge/README.md) · [Evidence and reproduction](REPRODUCE.md)
