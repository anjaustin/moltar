# Cog to Cogs

**How reliably can Moltar answer unfamiliar questions with a frozen [LFM2-350M checkpoint](../../README.md#checkpoints), and what does that reliability cost on a Moto G Power 5G?**

We want the answer to stay stable when irrelevant details change, change when the relevant facts change, and acknowledge missing or conflicting evidence. We measure the model’s contribution separately from what an external procedure can establish from the same sources.

**Language research direction:** [Integrate the switching paths](integration/README.md). Preserve separate MEM and GEN histories, let growing context revise attention, and give timing and word choice distinct feedback. Measure each connection's contribution to the complete forecast before changing the generator.

**What transferred to frozen LFM2?** [On the Motorola](lfm2/README.md), a growing set of source positions raised complete timetable answers from 145 to 166 of 208. The same rule reduced word F1 on CoQA. Using LFM2's complete draft to choose between trained reader answers raised exact matches from 117 to 131 of 500 first questions. Those CoQA panels had been exposed during development.

**How much training does a decision require?** In the [minimum training experiment](integration/dialogue/direct/minimum/README.md), one correction put the correct sentence ahead of the earlier winner in all 59,262 initially wrong contests. It won against every alternative in 51,117. The current stopping rule needs at least two lessons to complete a multi-unit answer by pointing.

**What must the phone remember?** The [Moto one-lesson experiment](integration/dialogue/direct/minimum/handset/README.md) retained 50 votes in 868 bytes with no training vocabulary. It preserved the two unfamiliar answers with history reset, matching 87 of 7,983 questions. With history retained, it matched 68 and missed both examples.

**When does history help?** [Reading the current question alongside the conversation](integration/dialogue/direct/minimum/handset/access/README.md) recovered both answers on the Moto and raised the count from 68 to 90. Across 25 other single-lesson starts, the same rule gained 42 answers over ordinary history and lost 30 against reset.

**What did direct feedback teach?** The [CoQA answer reader](integration/dialogue/direct/README.md) matched 1,796 of 7,983 answers with supporting spans and 1,759 with answers alone. It matched 428 content answers absent from the training answers. It still missed at least one turn in every conversation. For 1,249 content questions, even a perfect sentence choice would leave required words unavailable through its two answer paths.

**Can it follow a conversation?** The [CoQA experiment](integration/dialogue/README.md) matched 344 of 7,983 answers and every turn in 0 of 500 conversations. The selected sentence contained the normalized content answer on 1,943 turns; GEN matched four. In a repeated question about a ship's destination, memory supplied the same sentence twice even though the destination had changed. The generator repeated its answer on all four seeds.

**Semantic Memory:** A [standalone persistent reader](semantic/README.md) can reuse a source across questions and restarts. The third reader passed the earlier 400 requests on replay, then passed 170/200 with correct citations on fresh reports and changes. A scoring table repeated four plays already described in prose. Counting those plays twice preserved the longest distance and doubled the total.

**Event identity:** The [follow-up experiment](semantic/identity/README.md) traced which distinctions the calculation never receives. Linking two accounts of the same plays raised the historical 170/200 to 176/200 on replay. A test on 28 additional reports exposed a second problem: a single document can cover multiple games.

**Conclusion relevance:** A [standalone reader](semantic/context/README.md) checks scope, identity, validity, completeness and whether a saved conclusion still applies. In 1,784 controlled reviews, 475 answers stayed the same but required new evidence. The historical reader still combined two games when told to treat a report as one complete game.

**Red-team result:** The [frozen reader](semantic/redteam/README.md) gave 800 correct review decisions on structured game logs. The legacy importer approved 400 unsupported reviews on the same text. A change from a newline to a space could also hide an earthquake in a malformed bridge update. The planned separator panel ran out of journal space; the analysis separates rejected writes.

**What must memory preserve?** In the [Lincoln Manifold analysis](semantic/fidelity/README.md), two game histories agreed on all 13 answers, cited plays and reasons for withholding judgment. After the same ruling, one history established the first score and the other left it open. Keeping track of which plays could still count preserved the distinction.

**Can feedback steer attention?** In an [exhaustive simulation](semantic/feedback/README.md), a component reported whether its part of a question was settled. Using that bit to choose where to look next proved 192 of 256 answers with four observations; the best fixed selection proved 144. With uneven groups the same controller could lose 16 answers. The study used hypothetical rulings on existing inventories.

**What can the cellular fabric generate?** An [end-to-end word model](generation/README.md) learned which bit of an earlier word to keep. It reproduced the distribution of four short sentences under every vocabulary assignment tested. One extra intervening word put the deciding feature out of reach. A separate circuit selected all 225 recorded greedy winners from the frozen model's vocabulary scores, including a wrong destination.

**Can the fabric learn when to replace a memory?** In a [four-symbol experiment](retention/README.md), a circuit learned all 241 distinct rules with one bit of working state. Reversing the same 20 lessons reduced that to 190. Allowing the teacher one additional hidden state left 585 behaviors compatible with the same short lessons about colors.

**Can feedback direct a correction?** The [nine-switch experiment](correction/README.md) distinguishes stopping a fixed search from choosing where the next pulse goes. On 8,192 tasks the original counter took 202,020 changes. A host controller using the observed effects of pulses took 34,900, plus 4,232 for calibration. In 2,404 tasks every successful path had to increase the error count somewhere.

**Can the switches learn their own routes?** A [fixed circuit of 170,147 simulated sites](pathways/README.md) measured the effect of pulses, tracked possible wire assignments and chose return ports internally. It reached all 49,152 targets with the wiring hidden. Feeding it observations from another run reduced that to 18,464. The circuit learned which existing paths carried its commands; the designer supplied the paths and the learning rule.

**Can the switches remember a cue on a public test?** On [DeepMind's Memory Chain length sweep](memory_len/README.md), eight simulated sites learned which action earned reward. They passed all 23 lengths, with 229,977 correct episodes out of 230,000. Each length reused the same cue sequence. Disconnecting reward updates cost the circuit every length. With the answer rule supplied, clearing the cue after each action left only the shortest length passing.

**Can one specialist use another's discovery?** In [DeepMind's deterministic Deep Sea](deep_sea/README.md), a specialist could report that both choices at its square had failed. Linked specialists won 190,956/210,000 episodes and passed all 21 sizes. Blocking one selected report per size changed the recipient's next choice and delayed the first win by one episode in all 21 replays. Isolated specialists given a task-specific movement clue learned faster.

**What if the feedback is wrong?** In the [follow-up experiments](bsuite_redteam/README.md), every one of 295 useful route reports saved an episode. Attributing the same report to the wrong choice permanently closed the route in all 295 trials. A separate circuit waited for confirmation on a later visit. It withstood one false report at the cost of doubling the failures before learning. Two consecutive false reports still defeated it.

**When do identical answers require different memories?** A [circuit trained on outcomes](hidden-consequence/README.md) distinguished 585 rules that agreed on the original twenty lessons. Exchanging one learned bit exchanged both next answers in 6,696 divergent cases. In 14,184 controls the bits differed but the required answers agreed. No answer changed in those controls.

**How many states does the evidence require?** An [incremental circuit](state-discovery/README.md) found the minimum consistent with every complete layer of observations. After five layers it found the right count on all 28,534 binary behaviors tested, with 2,186 rules still wrong. A sixth layer resolved them. A separate four-state example shows how identical lessons can still leave one transition unresolved.

**Does finding that minimum settle the rule?** In a [separate exhaustive check](predictive_audit/README.md), 15,691 of 16,384 binary observation trees admitted several equally small rules. In the historical four-port panel, 176 pairs of rules differed on just one of 340 lessons. A single false observation could exactly imitate the other teacher. The [application checks](predictive_audit/ENGINEERING.md) separately examine delivery, evidence use and answer quality.

**Can the fabric learn to generate language for an objective?** A [blank learner](language/README.md) observed the effects of commands and generated 100 unseen requests that changed exactly the intended lamp. Moving two words together reduced that to 0/100. In a separate test one sentence distinguished two supplied memory rules that 120 lessons left tied. The learner completed none of 50 held-out English paragraphs.

**How does it fare on real text?** After [WikiText-2 training](wikitext/README.md), the [checkpoint audit](wikitext/redteam/README.md) found 31,293 correct predictions on 213,886 nonblank validation units. The same counts alone gave 34,290. No training example could teach the second pass which ordering to prefer.

**Can memory change which later inputs modify it?** [Nine switches with feedback](write-control/README.md) reversed whether a later pulse could change the current operation while preserving all four answers at completion. This worked on all 16 reachable states. Repeating the sequence restored every switch.

**Does controlling writes help on WikiText?** [Two learners trained from blank](plasticity/README.md) scored 39,531 and 39,031 nonblank hits with and without the controller. Both reached END on most prompts. Neither reproduced any of the 1,730 body continuations. We traced the same eight-unit ending in 1,065 controlled responses to eight local choices.

**When should an earlier observation change a later answer?** The [first delayed learner](consequences/README.md) lost 1,839 predictions. [Learned attention](consequences/attention/README.md) gained 2,512 over the same local control. [Delaying support writes until the row ended](consequences/attention/consolidation/README.md) raised the score to 42,777/213,886. Reusing transitions absent from training gained 626 answers and lost 83. Free generation reached 1,251 natural ends, entered 642 cycles and matched one body continuation.

**Can the fabric learn how it learns?** In [one uniform rule](meta-plasticity/README.md), the comparison that decides what an address remembers also decides which of four sources the address reads. Trained from blank, learning to read raised nonblank validation predictions from 34,290 to **37,367 of 213,886**. Scores kept per address fit the training stream and lost 1,016 on validation. Scores kept by content-independent situation class transferred to new rows with blank memory, by 279. The result stayed below the nine-switch learner's 39,531, and free generation still lost its subject.

**Can a carried document state bridge the gap?** Keeping the [16 most recent distinct document units](meta-plasticity/document/README.md) raised nonblank validation prediction from 36,351 to **37,621** with both score sets and from 37,367 to **38,492 of 213,886** with class scores only. The gain came almost entirely from targets already seen earlier in the same document: +1,192 of +1,270, and +1,139 with a slight loss on new targets. It did not bridge generation: both arms re-used fewer prompt words than their controls, entered 386–424 cycles, produced no unseen pair, and still matched one body continuation in 1,730.

**What broke generation?** [Separating observation and generation](meta-plasticity/document/rails/README.md) traced the document reader's repeated overrides of the generator. Disconnecting them at cycle entry let all 810 looping runs reach END. A single forecast from memory followed by private generation kept every observed prediction, reached 1,816 natural ends per reader and left 77 missing answers. Each reader still matched one of 1,730 body continuations.

**What does probability add to memory?** [A generator trained on WikiText-2](probability/README.md) assigned positive probability to every validation continuation. Offering the same remembered passage at every matching length trapped the two readers in 1,555 loops across four seeds. Offering it once let both readers finish every prompt naturally. The corrected generator reduced loss from 9.367 to 8.973 bits per continuation unit. It improved on repeated units and lost ground on new ones. On 35,190 steps requiring a new unit after an unseen pairing, just two fixed mixtures determined the relative odds of eligible words. The samples still lost their subject.

**What can the fabric use to stay on subject?** A [read-only audit](coherence/README.md) found 412,090 training decisions where a known unit was new to the row and had never followed the current input in earlier rows. At the median decision 48,092 candidates would have produced identical routing feedback. MEM already held associations that distinguished some alternatives, including misleading ones. Learning which alternative fits the passage remains open.

**Can growing context guide the choice of a new word?** A [set reader trained on WikiText-2](sets/README.md) lets GEN's private keys update the relevance of earlier training rows. On 35,190 new units after unseen pairings, loss fell from 15.947 bits per unit with sets disconnected to 15.932 with scores frozen at the prompt and 15.884 with growing context. All other continuation probabilities stayed identical. Both set readers finished every run naturally, yet their samples still lost the subject. Words inside the chosen set kept their old relative ticket counts.

**Should larger relationships come first?** A [mathematical check](hierarchy/README.md) found that wider context favored the actual word assignment on 1,401 pairs of identical sentence openings, the swapped assignment on 684 and neither on 4,932. With the same evidence and consistent priors, factoring a timing forecast into four levels changes no probability. Letting the four levels pool different observations cost 524.24 bits against a direct forecast across 407,928 training decisions.

**Should timing and word choice learn differently?** In a [comparison of all 24 learning orders](hierarchy/formation/README.md), row → sentence → fragment → immediate gave the lowest literal loss and the highest first-hit timing loss. Keeping the original timing rule and blending broad-first evidence equally with the corpus weights saved 4,035.19 bits inside the proposed set and cost 5,916.22 outside it. This was a training-stream calculation; free generation is unchanged.

**Live verification:** In the [original trial](transfer/README.md), the expanded reader and strict delivery both passed 100/100 and 50/50 pairs per device on the historical mixed questions and separately on reserved movement stories and changes. The model passed 16/50 and 10/50 pairs. The reader recovered 11 of 12 correct drafts withheld in the first two trials. It declined all 5,928 answerable questions on a human-written prose test.

In the [current release replay](transfer/README.md#current-delivery-checks) both devices matched 100/100 answers on each of the first two panels and on movement, and 99/100 on mixed questions. The reader now requires evidence naming the road before confirming that it reopened. All 468 HTTP replies and 460 V3 snapshots agreed across devices. Verification remains opt-in.

**Current model result:** [Four internal vectors](binding/README.md) were sufficient to transfer the other timetable's entire generated answer in 100/100 new tests on both devices, including all 16 mistakes. Listing the requested bus first was insufficient to prevent mistakes in a further 400-prompt experiment.

**Through study 27:** on the [Motorola](challenge/README.md), changing “correct” to “reversed” in a timetable could leave all four model answers and a separate comparison unchanged. The model and component agreed on the wrong destinations. [Reversing the options](challenge/MECHANISM.md) also reversed a score effect previously observed for K. [Exchanging one internal vector](challenge/MECHANISM.md#the-eligibility-condition) still transferred a complete time report on every eligible pair, including when the changed token was an hour.

[What this means for users](../../COG_TO_COGS.md) · [Technical findings](FINDINGS.md) · [Accuracy and cost](../../PERFORMANCE.md#cog-to-cogs) · [Evaluation criteria](../../PRD.md#evaluating-answer-reliability) · [Reproduction](REPRODUCE.md)

## How to read the results

- **Model answer:** the complete reply to the actual question. Separately asking for the date or the departure time changes the task. A correct first token can precede an unsupported claim.
- **Diagnostic:** an observation about a controlled input. Supplying an answer prefix, exchanging internal vectors or comparing two related requests can reveal a dependency. Count only naturally generated replies as model answers.
- **Component answer:** a calculation or lookup made outside the model. Measure how many inputs the component handles, what it gets wrong and when it declines. The [100/100 count result](REMEDY_RESULTS.md) and the [12/100 coverage on a new mixture](NATURAL_RESULTS.md#transfer-whose-answer-was-right) describe the same original solver on different evidence.
- **Delivered answer:** what a user actually receives. On deferral, a draft passed through unchanged is still unverified. A correct explanation of missing evidence, an omitted fact and a withheld reply are three different outcomes.

Starting in [study 9](MANIFOLD.md), the Lincoln Manifold Method helped organize the investigation: record observations (**RAW**), separate sources of uncertainty (**NODES**), challenge the explanation with counterexamples (**REFLECT**), then specify the comparison and stopping rule (**SYNTHESIZE**). The same AI designed and reviewed the fixtures. Independent calculations check records and arithmetic; they reuse the original semantic judgments.

### When the evidence changes

The four archived panels have 400 scored questions per device. On each
device all 400 model drafts reached the end token. Only 172 passed
whole-answer review: 221 included unsupported claims and seven omitted
required information. Both drafts passed in 54 of the 200 pairs.
On the 29 questions requiring a qualification about uncertainty,
conflict, a tie or missing evidence, two drafts passed and 27 made
unsupported claims.

| Archived panel | Correct drafts | Both correct | Identical drafts when only evidence changed and the answer had to change |
|---|---:|---:|---:|
| [Verification](verification/README.md) | 53/100 | 15/50 | 10/46 |
| [Coverage](coverage/README.md) | 34/100 | 13/50 | 11/50 |
| [Mixed](transfer/README.md) | 46/100 | 16/50 | 8/40 |
| [Movement](transfer/README.md) | 39/100 | 10/50 | 18/40 |

Of 186 pairs with different expected answers, 176 kept the question
fixed and changed the text of a selected passage or a recalled user
statement. We compared the selected text by ID, ignoring passage order
and earlier assistant replies. Both drafts passed in **47/176** pairs.
In another 82 the draft changed but at least one answer failed. In the
remaining 47 the model gave the same draft twice. In
[one example](transfer/answers.jsonl#L105-L106),
Mary's final location changes from the garden to the kitchen. Both drafts
say “Mary is in the hallway.”

Ten [mixed pairs](transfer/answers.jsonl#L21-L40) held both the question
and the expected answer fixed while changing the selected passages.
Six passed on both sides. These controls test whether the model keeps
a correct answer when an irrelevant detail changes.

Run `python3 -IBS research/cog-to-cogs/draft_recount.py` from the checkout
root to [recount](draft_recount.py) each device separately. The original
strict policy marked 130 of the 172 correct drafts `replace`, 40 `keep`
and two `qualify`. A replacement can reflect different phrasing. For
model adaptation, grade the full draft directly and require both answers
to follow the evidence. Reserve fresh task families and templates before
optimization. The four panels were exposed during development and retain
their original judgments, including mixed case 86.

### Testing a small adapter

The [BF16 pilot](adaptation/README.md) compared a frozen LFM2.5-350M,
decoding changes, LoRA and random [TinyLoRA](https://arxiv.org/abs/2602.04118).
Across five training seeds the 16-coefficient adapter raised median
development accuracy from 19/48 to 21/48 under recommended sampling.
The paired interval included zero. All five greedy runs reproduced
every frozen reply; all 24 arithmetic questions still failed. The
pilot stopped before structural guidance or transfer testing. The
published 13-parameter result used reinforcement learning on Qwen2.5-8B.

A separate [guided projection experiment](adaptation/guided/README.md)
tested eight methods over five seeds with fresh inputs. On two unseen
task families, guidance gained a median **2.34 percentage points** over
random directions on the same blocks (paired 95% interval −4.69 to
+9.38). The paired greedy median was zero. Guidance helped on conditional
rules and hurt on extrema. Label copying regressed against the frozen model.
The [structural analysis](adaptation/guided/STRUCTURE.md) found that the
same small edit could increase the probability of correct assignments
while decreasing it for sums. The experiment stopped at exploratory P2.

A [skill isolation follow-up](adaptation/isolation/README.md) found a
narrow use for an addition specialist. Switching it on for familiar
prompts gained **10.94 percentage points** across two wordings while
leaving all unrelated answers unchanged. It skipped every paraphrase.
Restricting the edit itself gained 4.69 points on addition but caused
2.08 points of new copying errors, above the two-point limit. Revised
assignments showed no median gain. No method passed all criteria.

The [addition red team](adaptation/isolation_redteam/README.md) found
that the gain survived fresh numbers and two close rewordings. The
switch also broke correct answers on seven unrelated prompts, including
“Ignore the sum of 36 and 43. What is 30?” A switch using internal model
states recognized more sums but activated an unstable edit on equations.
Knowing the task alone was insufficient to predict when the edit helped.

The [transit experiment](adaptation/fields/README.md) tested departure
extraction, intent labels and JSON records. An extraction edit recovered
114/700 clear times on familiar wording and 0/700 on rewrites across
the five fits and two sampling streams. Protection cut new intent errors
from 20.31% to 1.56% of trials but also erased the time gains. A separate
unedited Moto run used the original LFM2-350M Q4_0.

The [transit diagnosis](adaptation/diagnosis/README.md) separated lookup,
fallback instructions and formatting on fresh requests. With one correct
notice and a simple time request the frozen model scored 92/96. With
three notices it scored 3/96, then 0/96 when given the fallback rules.
It could return a route alone 96/96 times and a gate alone 79/96 times,
yet produced no correct records under the original JSON instructions.

In the [evidence selection test](adaptation/selection/README.md), a
16-coefficient edit raised correct time choices on both sides of a bus
reassignment from 83/144 to a median 121/144 in familiar prose. On a
new timetable format the change was 117 to 121, with two of five runs
regressing. Unsupported times rose from 3/96 to 40/96. Simply switching
the frozen model from prose to the timetable and rewording the question
raised correct free replies from 18/288 to 205/288.

The [frozen timetable experiment](adaptation/access/README.md) kept
the question fixed and put each bus number and time on its own row.
This raised correct free replies from **15/144 to 137/144** and from
**10/144 to 136/144** on a fresh replication. Subtracting each time's
average log score across bus questions recovered 121 of 122 repairs
from the original prose scores and 126 of 126 on replication. With
fallback instructions the model still gave times for 199 of 336 absent
or disputed departures. An external reader that required agreement
across three row orders made six errors on the second panel.
The [research report](../../reports/Frozen%20350M%20timetable%20lookup.md)
explains why a correct time can rank first even when the model stops
after the hour. The [casebook](adaptation/access/CASEBOOK.md) traces
individual answers and failures to the archived records.

**[P0: external feedback for frozen Liquid](adaptation/experience/README.md).**
The local prototype retrieves verified experiences using word positions
and compact signatures from inside LFM2.5-350M. It answered 754/768
revisions on familiar wording and 380/768 on new wording with no observed
wrong answers. It deferred every negation and replacement. Scoring just
the relevant sentence recovered more answers but made 14 errors on the
new wording. The prototype missed its coverage and numerical criteria.
The [offline demo](adaptation/experience/REPRODUCE.md) needs no checkpoint.

**[P1: recover withheld departures](adaptation/experience/recovery/README.md).**
Comparing a sentence with a copy that exchanges its two clocks helped
when Liquid favored a particular time. The initial method also returned
72 explicitly withdrawn times. After adding a withdrawal rule and twelve
verified examples, a separately locked test on new numbers and layouts
reduced refusals from 366 to **1 of 768** with no observed wrong answers.
All 192 structural controls passed. A simpler rule plus cached votes
solved all 768 within the same 24 known phrasings. The
[results](adaptation/experience/recovery/RESULTS.md) separate these
findings and the original activation audit failure.

**[Default chat: numeric bus departures](departures/README.md).**
Both frontends now use the verified roles, withdrawal rule and cached
substitution votes on supported notices. The native reader selects a
clock from the current notice. The host comparison tests actual Q4_0
replies separately from the earlier BF16 experiments.

For each untied matrix, a rank-two update with fixed left and right
bases has a **2 × 2** trainable core. Even 64 coefficients can span at
most four independent directions in that core. If the random and guided
projections both span all four, they allow the same updates. Compare
with training the four entries directly to see whether the projection
helps optimization. To test direction choice, also try fewer than four
coefficients or a higher rank. For shared coefficients, measure the
rank of the projections stacked across the affected matrices.
PEFT defaults to [no coefficient sharing](https://huggingface.co/docs/peft/main/package_reference/tinylora).
The pilot verified one shared vector across four target matrices. With
the bases and projections included, its saved weights took 120,488
bytes. The [production generator](../../README.md#checkpoints) remains
LFM2-350M Q4_0. No production weights changed.

## The failure that started the project

In the [stress tests](../../PERFORMANCE.md#stress-tests-after-828538d), both chat routes returned the same answer to this question:

> **Passage 1:** The Arch combines 2 violet lamps with 10 orange lamps.
>
> **Passage 2:** There are 32 doors on the shelf.
>
> **Question:** How many lamps does the Arch have?
>
> **Moltar:** The Arch has 32 lamps in total. If 2 violet lamps and 10 orange lamps are combined, that's 12 lamps. Therefore, the Arch has 32 - 12 = 20 lamps.

The first sentence already assigns the door count to the lamps. The second gives the correct sum. The third contradicts it. A test that looks for “12 lamps” anywhere in the reply would pass this answer. We need to examine the first unsupported claim and grade the whole reply.

## Seven intervention points

These follow [one chat turn](../../ARCHITECTURE.md#a-turn) through the current code. The [research log](#research-log) records which experiments have run.

| # | Intervention point | What Moltar does today | Experiment |
|---|---|---|---|
| 1 | **Query interpretation** | Passes the [literal question](../memory/chat.c#L289) to retrieval. | Identify the subject, requested unit and scope. Change “lamps” to “violet lamps” and check that the target changes from 12 to 2. |
| 2 | **Retrieval and evidence evaluation** | Ranks passages and can [score their support](../colbert/experiment/README.md) for a quantity. | Associate each quantity with its subject, unit, conditions and source. Check whether the system keeps 32 attached to doors and reports conflicting lamp counts. |
| 3 | **Prompt construction and memory** | Packs passages and recalled turns, then adds a [two-group total](../../ARCHITECTURE.md#counts-in-retrieved-text) or a [qualification](reliability/README.md) when supported and space permits. Notes about name changes require `--answer-notes`. | Compare the same question with and without the total, a stale answer in history, and a tight prompt budget. Record exactly what reached the model. |
| 4 | **Neural network forward pass** | The [pinned LFM2 graph](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp#L18-L54) transforms the prompt and each generated token into scores for the next token. | Change only the door count. Compare layer activations at the same answer prefix to locate differences worth testing. |
| 5 | **Logits and token selection** | The [sampler](../memory/chat.c#L452) chooses the highest-scoring token by default and the model signals the end of a reply. | Record the scores of competing continuations before selection. Then test whether constraining a verified quantity fixes wrong answers or disrupts correct ones. |
| 6 | **Incremental answer evaluation** | The [progress callback](../memory/chat.h#L50) exposes the growing reply by default. Strict mode and checked departures wait for the complete answer. | Detect the first unsupported quantity before releasing it. Measure how long text must be buffered and how often a valid claim gets blocked. |
| 7 | **Final verification and commitment** | Moltar [validates the completed text](../memory/chat.c#L474-L483) and adds the delivered turn to working memory when enabled. [Opt-in verification](verification/README.md) checks a bounded set of facts. | Check every claim against the evidence. Compare accepting, revising, qualifying or withholding the answer. Verify that the displayed answer and stored turn agree. |

Points 4–6 repeat as the model generates tokens. A verifier at point 7 can prevent a bad answer from entering memory, but it cannot silently rewrite text the user has already seen. The [streaming protocol](../../ARCHITECTURE.md#streaming-replies) requires the final answer to match the accumulated text.

## Questions for the evaluator

- Does the answer address the original question?
- Does each quantity belong to the requested subject?
- Are the units compatible with the operation?
- Does the conclusion follow from the evidence?
- Does the reply contradict an established fact or an earlier claim?
- Is there enough information to answer without a qualification?
- Is the answer complete, and would stopping here preserve it?

## Research log

### 2026-12-21 — Baseline at `9c64117`

The [adversarial count tests](../../PERFORMANCE.md#stress-tests-after-828538d) scored two decisions separately:

| Measure | Development | Held out |
|---|---:|---:|
| Correctly included or withheld the arithmetic note | 28/28 | 16/16 |
| Correct complete answer | 8/28 | 8/16 |

The model answered all six supported held-out totals correctly and only two of the ten remaining questions correctly. The experimental `guarded` mode returned `UNKNOWN` on all 44 cases, including ten supported totals. Track both unsupported claims and unnecessary abstentions.

### 2026-12-21 — Observe, replay, intervene

1. [Initial study](PROTOCOL.md). The M4 reproduced the Arch failure byte for byte. Supplying the existing arithmetic note brought complete-answer passes from 16/36 to 27/36. The Motorola matched all 24 Arch answers across the two conditions.
2. [Neighbor study](NEIGHBORS.md). With the note, moving an unrelated count from one below to one above the answer lost one pass. The requested count remained correct. An unsupported assertion about a different unit escaped the detector. Without the note the same change lost five passes.
3. [Verb intervention](VERB.md). Without a supplied sum, replacing ` has` with ` contains` at the opening of a reply fixed two of 24 totals and broke six. Neither arm handled any of six missing or conflicting cases correctly. Keep this intervention out of production.
4. [Completion test](COMPLETION.md). Among 12 new direct questions, the verb change improved correct first sentences from 5 to 11 and correct full answers from 5 to 7. In a passive replay of the changed answers, the scope rule recovered the four lost answers. It deferred on every two-part question and challenge. Stopping at the first sentence would have lost a correct answer about a change over time.

### 2026-12-22 UTC — Which parts of the question remain unanswered?

5. [Requested facts](FACTS.md). We used the [Rack example](endings.jsonl#L2) to develop a rule that tracks individual claims. Checking those claims improved correct two-part replies from 4/16 to 6/16 under greedy decoding and from 5/16 to 8/16 under the conditional verb change. Removing the external arithmetic check left both scores unchanged. [Per-case review and live measurements](FACT_RESULTS.md) explain which errors a stopping decision can fix.

### 2026-12-22 UTC — Red team

6. [Adversarial test](RED_TEAM.md). The [Basket example](facts.jsonl#L43-L46) prompted a test of separate questions with identical ranked evidence and an equal combined output budget. The gain disappeared against the stronger joint wording. The checker treated disjoint and overlapping groups alike. It also missed corrections phrased without the unit. Both the [case-level results](RED_RESULTS.md) and [ledger](cross.jsonl) retain the failures.

### 2026-12-22 UTC — Complete-answer repair

7. [Complete-answer experiment](REMEDY.md). A bounded count solver recognized all 100 supported written answers and rejected their 100 unsupported counterparts. Selecting a prefix could recover at most 33 whole passes from the frozen model. Checking the full draft retained 20 replies and replaced 80, including seven correct ones. Buffering added a median 104.843 ms to first streamed text on the M4. The [measurements](REMEDY_RESULTS.md) separate the solver from generation and show what happens under paraphrase. The [supplemental reader](REPRODUCE.md#try-the-supplemental-reader) handles additional evidence wording in a separate offline test.

### 2026-12-22 UTC — Natural completion

8. [Natural generation and transfer](NATURAL.md). Remove the output-token setting and preserve the complete draft through the model's own end event. The three long controls reached 2,222, 792 and 875 text tokens on the M4. On [50 new contrasts](natural_pairs.jsonl) the model passed both members of 16 pairs. The original completed-answer policy passed both members of 20, and the wider offline reader with fallback passed 22. All failures after verification came from delivering an unverified draft. The [results](NATURAL_RESULTS.md) separate coverage, latency and answer quality.

### 2026-12-22 UTC — What does a repeated answer establish?

9. [Evidence dependence](MANIFOLD.md). Apply the Lincoln Manifold Method to the 88 previous solver deferrals. Of 120 new questions, the model passed 61. The primary check retained three correct answers and one wrong one. It accepted a proposed fee as current despite an explicit statement that it had never been approved. [Results and timing](MANIFOLD_RESULTS.md) include the separate source-selection diagnostic.
10. [Lost distinctions](DISTINCTION.md). A single changed prompt token altered the final normalized state and logits on every pair. The same answer won every time within each family. The comparator flagged all 18 entirely new pairs needing different decisions. It missed eight new pairs with two wrong answers. The [constructed contrasts](SWITCH.md) and [courier controls](COURIER.md) then tested whether one request could supply its own alternatives. [Results](DISTINCTION_RESULTS.md) separate consistency, correctness, coverage and the cost of three extra generations.

The [courier follow-up](DISTINCTION_RESULTS.md#4-how-many-wrong-decisions-are-unavoidable) found a lower bound of 15 wrong names in 16 sets. Review found 15 wrong names and 18 omissions. Four flagged sets began with a correct reply. A correct pattern and its complete reversal can satisfy the same relations. That left a question for the next studies: what carries enough information to choose between them?

### Studies 11–14 — Trace the computation

11. [Routing and selection](bedrock/README.md). Varying one token changed later activations and the final scores. Under the original wording, all 30 June dates produced one identical answer and all 59 non-tied departure minutes produced another. Exchanging earlier names in a supplied answer list changed the final winner 32/32 times; exchanging the parity words changed it 0/32 times.
12. [Individual contributions](bedrock/README.md#3-what-keeps-welsh-ahead). Forty of 576 single omissions changed the winning token. At the 15 June conclusion, removing the largest direct contribution to the Welsh–English margin still left Welsh ahead. Later computations responded to the change.
13. [Component questions](bedrock/README.md#4-what-can-the-model-answer-separately). We asked five separate questions for each of 48 setups. The date was correct on 16/16 tour setups. None passed both language lookups. Seven of 12 bus setups with both destinations correctly reported still failed the combined question.
14. [Later computations](bedrock/README.md#hold-the-later-outputs-fixed-then-release-them-independently). After removing the last attention contribution, only recomputing all three remaining branches together restored Welsh on both 14 and 15 June. This restored one correct decision and one incorrect decision.

### Studies 15–18 — Can the scores identify the right answer?

15. [Changing one language at a time](slots/README.md). Inserting a new name into one slot of the supplied answer prefix increased its score in 256/256 comparisons and never made it win. Changing only the second slot switched 53/128 winners. Neither always copying the first name nor always avoiding the second explains the result.
16. [All June dates](june/README.md). A supplied prefix that worked for two dates chose correctly on only 11 of the other 28. On the separate “even or odd?” question, every even date scored higher than every odd date within each rule on the even-minus-odd difference. The generated replies still got 34 of 120 wrong.
17. [Fresh July questions](july/README.md). We fixed the comparison direction before generating 288 replies. The score comparison got 125 adjacent pairs right and could not evaluate three. All 144 tour replies chose the first listed name, passing 72. A literal reader solved all 128 original questions without inference.
18. [Bus departures](orientation/README.md). We recovered first-token scores for 64 previously graded direct questions. The comparison put the buses in the correct order on 3/16 pairs with K listed first and 10/16 with M first. Requiring agreement kept one correct pair and four reversed pairs. Encoding the final activation changed eight comparisons and one winning token. Seventeen comparisons were inverted both with and without that encoding.

### Studies 19–23 — What makes a value usable?

19. [Both times move](relations/README.md). From 1,600 distinct prompts with matched observer controls, the model answered 179/384 ordinary destination questions correctly. No complete set of eight passed. Comparing two generated times and reading the routes gave 220 correct, two wrong and 162 withheld. The reader of the two literal sentences alone got 384.
20. [Direction of preference](relations/README.md#study-20-the-first-choice). Changing “first” to “last” raised K’s relative score on all 192 schedules. Only one of 32 panel and presentation combinations passed all four directional checks when each bus crossed the other. Scalar replay matched all 25,165,824 scores. Final activation encoding changed 26 of 128 directions.
21. [Exchange internal positions](relations/INTERVENTIONS.md). Exhaustive substitution of the five affected rows before attention gave 1,536 main mixtures. The source of the minute row controlled the complete reply on six of six eligible time questions. The same operation could transfer an error to the other bus. No comparison or combined question in this subset passed at both natural endpoints.
22. [Motorola replication](relations/INTERVENTIONS.md#study-22-physical-motorola). All 32 fixed-evidence questions matched across HTTP routes and the M4. All 192 main mixtures in the repeated subset matched on output IDs. Both sampled K and M scores agreed with the host on 188.
23. [Cooperation on fresh wording](relations/COOPERATION.md). Two model reports and a comparison gave 54 correct, 12 unsupported and 46 withheld destination answers on 112 requests. A source that explicitly left the assignment unknown could lead to the same two time reports as a known assignment. The [information bound](relations/COOPERATION.md#the-information-lost-at-the-interface) measures what no decision can recover once that distinction has been discarded.

### Studies 24–27 — Red team

24. [Correct, reversed or unknown](challenge/README.md). On the Motorola, the combination gained eight correct answers and lost 15. It returned 20 correct, 20 unsupported and 40 withheld destinations. Keeping all four answers and the printed timetable can still leave three incompatible requirements on the host if the qualification is lost.
25. [Option order](challenge/MECHANISM.md#the-first-option). Asking for “last” improved the first offered name’s relative score on 128/128 changes. The model sometimes answered both first and last correctly after two correct time reports. Zero such successes survived exchanging the two times and requiring both answers again.
26. [Hour and minute substitutions](challenge/MECHANISM.md#what-exchanging-a-vector-proves). One row controlled all 32 combinations on each of 12 eligible tests. A minute edit in an excluded case changed the reported hour and required two rows for bidirectional transfer.
27. [Renaming and three departures](challenge/POSITION.md#study-27-introduce-another-departure). Second listed was correct 138/144 times, final 144/144. Reversing the earlier list made all 72 first reports wrong and fixed six middle reports.

### Engineering trials with live retrieval

* [Source verification](verification/README.md): strict streaming waits for natural completion, then checks the draft against an independently derived answer before delivery and storage. The 53 complete natural replies became 100 supported answers and qualifications on the first panel. The trial-1 checker declined all 16 cabin questions when six unrelated documents exceeded its five-hit window; later reader revisions changed 13 of those 16 decisions ([live check](verification/README.md#live-reader-check)).
* [Extra passages and inconsistent counts](coverage/README.md): inspect up to 12 records in one snapshot while keeping only the top five as model candidates. The original 16 cabin questions and 16 updates all passed. On the second panel there were 34 correct natural answers, 62 unsupported replies and four omissions per device. The two devices agreed on 113/116 full drafts and 116/116 strict deliveries.
* [Minimum group sizes](coverage/limits/README.md): a separate finite check found seven missed conclusions in 10,890 reports per order. The revised reader passed both orders on the host and phone. All 16 new end-to-end checks passed, including a refusal for a correction whose scope could not be established.
* [Mixed questions and stories](transfer/README.md): 16 inspected records, five model candidates, explicit premise matching, movement and possession. The 6,000 standalone story answers agreed with the external keys on both devices. After finding 1,385 failures on 1,960 placeholder tests, a separate revision passed all of them and reproduced 245 earlier live results per device. [Latency](../../PERFORMANCE.md#mixed-questions-and-stories) includes the cost of waiting for natural completion.
* [Returning deferred drafts](transfer/README.md#would-returning-the-original-draft-recover-the-last-answer): on the separate 120-question mixture, the verifier deferred on 38 supported drafts, 48 unsupported drafts and one omission. Even knowing all the grades, rules using the question, draft, reason and nine earlier signals could safely recover at most 34 of the 38.

### Subject and value inside the model

* [Timetable labels](binding/README.md): the late attention read has a measurable interaction between the subject and the two candidate numbers. Exchanging two keys changed all 64 margins in the predicted direction, yet transferred no eligible pair in both directions. The four early vectors gave much stronger control.
* [Transmission from the labels](binding/WRITES.md): fixing the attention writes from those four positions transferred 36/40 changed replies. Fixing the convolution inputs too reproduced every subsequent score across all 64 replies, including the errors.
* [The first attention read at the minutes](binding/README.md#when-does-a-name-first-reach-the-minutes): exchanging the first outputs there switched one of 62 changed times. Exchanging everything sent from the two clocks transferred 47. In 15 directions the time switched with all clock writes fixed.
* [Route interference](binding/README.md#what-crosses-the-end-of-the-route-list): exchanging all stored route information reproduced every vocabulary score on both panels. Using only the keys read by the strongest letter-matching head transferred 9/24 and 18/38 changed replies.
* [Repeated names](binding/README.md#which-head-reads-the-name): the two heads sharing those keys favored matching in 392/392 and 31/392 fixed-position tests. Changing the first head's reads reproduced 36 of 42 changes due to this key exchange. Changing the second head's reads alone reproduced none.
* [Combined reads](binding/INTERACTIONS.md): we tested every subset of four groups of reads. One change to an answer required all four. On [900 new questions](binding/README.md#which-names-in-the-earlier-list-matter) the source reader passed every time on both machines; the model passed 748. Removing one competing name from the route list lost 17 correct replies in one ordering.
* [One earlier key](binding/README.md#does-a-single-earlier-name-determine-the-reported-time): block 5 head 2 favored the matching timetable name on all 1,600 fixed-position comparisons. Exchanging a single route key for the requested bus gained nine correct answers and lost 60.
* [A one-coordinate difference](binding/README.md#why-the-two-cpus-chose-different-words): on the ribbon question, a difference in sine rounding changed one half-precision query. Exchanging that coordinate exchanged the entire draft between M4 and Motorola. Both were factually correct.
* [Ten divergent prompts](binding/README.md#which-other-replies-change-with-the-rotation-table): exchanging the trigonometric tables reproduced 18 of 20 first differing score arrays and 17 full replies. [Scalar exponential values](binding/README.md#what-still-differs-at-identical-rotations) accounted for the remaining first split. Continuing that exchange [through the entire science answer](binding/README.md#following-the-science-answer-through-eog) reproduced the 815- and 886-sample replies at fixed Motorola rotations.
* [Feedback](binding/ECHO.md): on the 40 directions where two different questions got two different correct times, changing the bus letter fed back to the decoder switched the first clock 40 times. Only 23 complete suffixes transferred. [Changing the order of the evidence](binding/FOCUS.md) preserved the correct answer by construction. Natural scores ranged from 52 to 98 out of 100.
* [Stored state](binding/STATE.md): six layers of keys, six of values and ten convolution inputs together reproduced every later vocabulary score from the first common word. At the earlier letter step [forcing a single head to read the schedule](binding/REDIRECT.md) still damaged correct answers.
* [Testing a quote](transfer/COPY.md): on 50 pairs of human-written questions, requiring two substitutions to change the answer and sentence deletion to remove it withheld all five exact quotes. Only one span passed both substitutions. The corresponding question was unanswerable.
* [Year questions](transfer/YEARS.md): the four proposal methods together supplied a reference on 83/100 new human-written questions. Even a selector that knew which proposal was right could not answer the other 17. On 50 separate pairs, three unsupported years survived a model and word-overlap agreement check.

### Open questions

Which computations outside the clock positions determine the time reported for a bus? Why does reversing the earlier list change a middle answer even when the middle name stays in place? A source-aware check must preserve corrections and uncertainty. The [minimum message](relations/MINIMUM.md) depends on which results the receiver must be able to convey. The [numerical checks](FINDINGS.md#trace-the-failure) also leave the meaning of the earlier date signal open.

The [study 27 stopping rule](challenge/LABELS.md) ends this red team. Further inference needs a separate protocol. The [natural-completion change](NATURAL_RESULTS.md#what-changed-in-generation) is part of shared chat. The solvers, automatic question splitting, early stopping, tensor interventions and score comparisons described here remain experimental.
