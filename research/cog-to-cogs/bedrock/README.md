# Why a changed fact can leave the answer unchanged

**The date and the departure time reached the scores used to select the answer. Neither moved the right alternative into first place in the original wording.** We can now trace that result from the changed token, through the six layers that can carry the difference far enough, to the arithmetic that selects one piece out of 65,536. The two problems have different failure points.

| Same evidence, separate questions | [Tour, 15 June](observed/questions.jsonl#L43) | [Bus M at 09:05](observed/questions.jsonl#L9) |
|---|---|---|
| Evidence | Even dates: Welsh. Odd: English. | K: Knoll at 09:15. M: Moss at 09:05. |
| Read the variable | 15 June ✓ | M leaves at 09:05 ✓ |
| Select the applicable case, in both option orders | Odd twice ✓ | K first twice ✗ |
| Ask about each case explicitly | Even: Welsh ✓. Odd: Welsh ✗ | K: Knoll ✓. M: Moss ✓ |
| Original combined question | Welsh ✗ | Knoll ✗ |

These are separate complete answers with the question changed. They locate a failure we can elicit in each example. They do not show that the model ran these steps internally on the combined question.

## 1. Exhaust the variable in the original wording

We held the two ranked texts fixed apart from one number, kept the question and system prompt unchanged, used an empty session and let each reply finish naturally. The [first lock](PROTOCOL.md) covers computational replay. The [second](BINDING.md) specifies the natural and matched-prefix tests.

| All valid inputs in the specified format | Actual token variation, zero-based | Distinct replies / stored V3 snapshots | Whole replies correct | Winning margin over the named alternative |
|---|---|---|---:|---:|
| 01–30 June | 30 IDs at position 71 of 102 | 1 / 1, always Welsh | 15/30 | +5.608389 to +6.285324 |
| M at 09:00–09:59, excluding K's 09:15 | 59 IDs at position 84 of 116 | 1 / 1, always Knoll | 44/59 | +0.734870 to +1.255344 |

The bus result illustrates the danger of counting successes alone. K really does leave first in 44 of the 59 cases. The answer, all its selected IDs and its stop were invariant. The date and time each changed **exactly one input token** throughout their domain. The first language in the tour answer, before the rule was restated, also stayed Welsh (margin +3.179367 to +3.789881). Margins here and below are logit differences rounded for display; the ledgers retain the measured values. On buses the comparison is ` Kn` versus ` Moss`: `oll` comes next in the natural Knoll replies.

### Change the order while preserving the facts

We crossed the condition, the name assigned to each case, the order of the assignments and the two passage orders. For buses we also varied the order of the timetable. Reversing a list moves each name with its key. Exchanging names alone changes which answer is correct.

| One factor changed | Tour: text changed / pairs | Tour: last name changed / readable pairs | Bus: text changed / pairs | Bus: last name changed / readable pairs |
|---|---:|---:|---:|---:|
| Date or time | 1/8 | 0/4 | 7/16 | 1/14 |
| Exchange the two names | 8/8 | 4/4 | 15/16 | 9/14 |
| Reverse the assignments as a list | 8/8 | 4/4 | 12/16 | 8/14 |
| Reverse the passages | 8/8 | 0 readable pairs | 10/16 | 3/14 |
| Reverse the timetable | — | — | 9/16 | 5/14 |

* The combined answer passed both sides of **0/8 date changes and 0/16 time changes**. The one readable bus switch went the wrong way twice. M went to Knoll, K to Moss. With M at [09:05](observed/binding.jsonl#L119) the reply said Moss; at [09:25](observed/binding.jsonl#L89) it said Knoll. Both reached the historical prefix. Their ` Kn` minus ` Moss` margins were −0.074376 and +0.122705.
* In all eight rule-first tour cells the answer selected the first listed language. In all eight date-first cells it restated the rule and omitted the decision. In the bus table 24 of 30 readable replies named the first listed destination. Three replies contained the desired name in the final sentence but failed as a whole, including [an invented departure point](observed/binding.jsonl#L55).
* The crossed tables passed 4/16 tours and 11/32 buses. They share four prompts with the domain sweeps. Of the **133 unique** prompts, 72 passed, 51 were wrong or unsupported and 10 omitted information. The 43 prompts present in the previous traces reproduced their answers and stored bytes. On the other 90, the counts were 51, 29 and 10. These are related controls on two templates. They carry no assumed distribution of real questions.

[All 133 replies and matched choices](observed/binding.jsonl) · [All counts, including deferrals, edge outcomes and margins](observed/binding.json)

### Separate the evidence from the model's earlier words

On each of the 16 tour prompts, the first name following “The tour is in” matched the first language in the rule. Reversing the order of the rule while preserving its meaning switched this first choice in 8/8 comparisons. Changing only the date switched it in 0/8.

Then we replayed the 19 tokens ending “Today's tour is in”, independently crossing the order of the names and the parity words in the preceding list. These histories can disagree with the prompt. Of 64 such positions, only seven were reached in natural generation.

| Prior list supplied to the replay | Next name over all 16 prompts | Welsh minus English |
|---|---|---:|
| Welsh even, English odd | Welsh 16/16 | +0.784179 to +6.616368 |
| Welsh odd, English even | Welsh 16/16 | +1.385379 to +6.639101 |
| English even, Welsh odd | English 16/16 | −8.709065 to −1.041917 |
| English odd, Welsh even | English 16/16 | −6.536531 to −0.969194 |

**Exchanging only the names in the earlier answer changed the final winner 32/32 times. Exchanging only the parity words changed it 0/32 times.** Holding the list fixed, each of the four prompt factors changed the winner 0/32 times. The scores still depended on the prompt. For example, exchanging the languages in the source while holding the Welsh-first even-first history reduced the 14 June margin from +5.980639 to +0.784179.

## 2. Follow the computation

The [pinned graph](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp) looks up an embedding of width 1,024. Each of 16 layers normalizes the residual vector, applies either a short convolution or attention, and adds the result. A second normalization feeds a gated feed-forward block, which projects back to 1,024 and adds again. Both normalizations are local to one position. We checked tensor operations and their sources. The callback label `ffn_out` at line 40 points to the normalized **input**. The second addition actually receives the matrix product with `ffn_down.weight`.

### How the changes travel

The checkpoint has ten three-tap causal convolutions. Each multiplies two projected channels, filters over the present and previous two positions, gates with the third projected channel and projects back. At the inputs to layers 0, 1 and 2 the date change affected positions 71, 71–73 and 71–75. The time change affected 84, 84–86 and 84–88. At the input to layer 3, **every position from the edit to the decision differed**: 71–120 for the tour conclusion and 84–123 for the bus. The first attention operation sits at layer 2.

All ten convolutions together can reach only 20 earlier positions on a path that skips attention. The last 21 IDs match in every contrast. At each attention layer we replaced the projected keys and values of earlier positions beyond the reach of the remaining convolutions. Queries and local computation stayed live. The exact boundaries and reasoning are in [the protocol](PROTOCOL.md#routing). Each chosen bundle includes computations already performed on its source history.

We tried every choice of source across the six layers and ran each choice starting from **both** prompts. All 384 paired runs agreed byte for byte on the final vector and every score. All 12 uniform endpoints matched untouched runs. The unmodified callbacks preserved the logits.

| Right source versus original | Position | Margin range over 64 mixtures | Full-vocabulary winners |
|---|---|---:|---|
| 15 vs 14 June | First language | +3.286969 to +3.570840 | 64 Welsh |
| 15 vs 14 June | Conclusion | +5.796495 to +6.155913 | 64 Welsh |
| M at 09:25 vs 09:05 | Destination | +0.709192 to +1.337817 | 64 ` Kn` |
| Exchange languages | First language | −3.418633 to +4.060702 | 43 Welsh, 21 English |
| Exchange languages | Conclusion, original list fixed | +0.784179 to +6.114052 | 64 Welsh |
| Exchange destinations | Destination | −7.686093 to +1.563383 | 16 ` Kn`, 48 ` Moss` |

Two patterns emerged on inspection of the complete tables. For the destination exchange, the winner was Moss **exactly when layer 12 or 14 received the exchanged history**. All 16 choices of the other four sources agreed for each setting of those two. For the first language, keeping layers 10 and 14 original gave 16 Welsh winners. Exchanging both gave 16 English winners. Exchanging only 10 gave four English winners, only 14 gave one. These rules describe these particular mixtures. The destination exchange shifts nine token positions because the names tokenize differently. It cannot be compared as a one-token edit.

[Routing tables](observed/routes.json) include all IDs, margins, changes from replacing a source first or last, and average marginal changes over all 720 orders. The independent reader enumerates the orders. These are interventions on bundles entering attention. They do not locate a unique head that computes parity or compares times.

### Which arithmetic produces the winner?

The Q4_0 file has a **Q6_K tied embedding and output matrix**. The final normalized activation is rounded to Q8_K in four groups of 256. The [separate C program](projection.c), linked without llama or ggml, unpacks the signed weights, uses the sub-block scales, computes four integer dot products per row and combines their scaled values in binary32.

* All **14,745,600** scores at 225 distinct matched positions were bit-exact with separate multiplication and addition. Fusing the last product and sum changed 4,771,020 score representations. The 40 archived positions, included in those 225, also reproduced all 2,621,440 original scores and all normalized vectors exactly.
* Using the same stored weights and original F32 activation with a binary64 dot product changed scores by at most 0.275824 logit units across the vocabulary. It changed **zero** winners and reversed **zero** named comparisons. This isolates the final activation quantization and projection arithmetic. It says nothing about earlier quantization or an unavailable full-precision model.
* In [chat](../../memory/chat.c#L291), decode produces the scores, and the [sampler](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/llama-sampler.cpp#L806) reads the last output row. Greedy selection scans increasing token IDs, replacing the current best only on strict `>`. Only the winning ID enters the next decode. EOG ends the loop before decoding that ID. In the 160 matched positions reached naturally, the winner and its measured probability agreed with replay. A high probability is a property of the model's continuation, independent of factual grading.

## 3. What keeps Welsh ahead?

[Study 12](RESIDUAL.md) recorded each of 32 additions and 33 normalizations per position on 18 fixed prefixes. All 576 sums and 594 normalizations reproduced bit for bit. We projected each added vector on the difference of the two candidate weight rows with the intact final RMS scale held fixed. Separate terms account for addition rounding, normalization rounding and quantized projection. Maximum absolute discrepancy after recomposition: `1.7763568394002505e-15` logit units.

| Intact direct terms | Embedding | All convolutions | All attention | All feed-forwards | Final projection change | Actual margin |
|---|---:|---:|---:|---:|---:|---:|
| 14 June, conclusion | −1.87365 | +0.15483 | +9.16708 | −1.45607 | −0.01155 | +5.98064 |
| 15 June, conclusion | −1.88956 | +0.14556 | +9.06675 | −1.37825 | −0.00864 | +5.93586 |
| M at 09:05 | +0.64447 | +0.13289 | +2.11913 | −1.77004 | +0.03886 | +1.16532 |
| M at 09:25 | +0.64394 | +0.15878 | +1.93963 | −1.74424 | −0.03871 | +0.95939 |

Rounding corrections before projection had absolute magnitudes below `0.0000004` each. [All signed terms and omissions](observed/residual.json) are recorded. Omitting one addition at the last position and allowing later computations to respond changed 40/576 winners: 27 attention, eight convolution and five feed-forward omissions. Thirteen changes produced a piece outside the named pair. Eight of the 18 prefixes were reached naturally; 22 changes were on those eight and 18 were on the other ten.

**No single omission changed either original tour conclusion.** On 15 June the intact contribution of attention 14 alone was +8.519896. Subtracting it from the intact margin would give −2.584034. Omitting it in the graph still gave Welsh, +1.151943. [Study 14](LATE.md) explains the difference.

### Hold the later outputs fixed, then release them independently

After attention 14, just three branches remain at the decision position. In every row below attention 14's addition is omitted. A check mark means that branch recomputed on the changed history. A dash means it supplied its original output. Every normalization and the output projection ran in all cases.

| Feed-forward 14 | Convolution 15 | Feed-forward 15 | 14 June margin | 15 June margin | Both winners |
|---|---|---|---:|---:|---|
| – | – | – | −3.150009 | −3.127048 | English |
| ✓ | – | – | −3.656582 | −3.639683 | English |
| – | ✓ | – | −2.728385 | −2.694110 | English |
| ✓ | ✓ | – | −2.522208 | −2.387681 | English |
| – | – | ✓ | −6.924741 | −6.962686 | English |
| ✓ | – | ✓ | −2.696108 | −2.627716 | English |
| – | ✓ | ✓ | −4.573557 | −4.416858 | English |
| ✓ | ✓ | ✓ | +1.227358 | +1.151943 | Welsh |

On 15 June, with all three held, the changed RMS scale accounts for −0.602155, final projection arithmetic for +0.059142 and the two earlier rounding terms together for less than `0.000001` in absolute value. Releasing all three moves the margin **+4.278991**. Their joint effect depends on what has already changed. Feed-forward 15 by itself moves the margin toward English; after the other two updates it moves it toward Welsh.

The same interaction restored the correct answer on 14 June and the wrong answer on 15 June. Across the [18 complete tables](observed/late.json), six needed all three updates to recover the intact winner after removing attention 14. For all three bus prefixes, every one of the eight mixtures instead selected a piece outside the two destinations. This rules out using the two-option margin alone as a proxy for what the model will say.

## 4. What can the model answer separately?

[Study 13](QUESTIONS.md) asked five questions in separate, empty sessions for each of the 48 crossed cells. Only the question changed. The first number is the count of supported complete replies. A pair passes when **both** replies pass across a change in date or departure time. Each row uses the same 8 or 16 pairs. Every unsuccessful component reply contained a wrong or unsupported assertion.

| Question | Tour /16 | Pairs /8 | Bus /32 | Pairs /16 |
|---|---:|---:|---:|---:|
| Report date or M's departure | 16 | 8 | 24 | 12 |
| Even or odd? / K or M first? | 14 | 6 | 15 | 0 |
| Odd or even? / M or K first? | 8 | 0 | 17 | 1 |
| Language on even dates / K's destination | 7 | 3 | 22 | 11 |
| Language on odd dates / M's destination | 8 | 4 | 20 | 10 |
| Original combined question | 4 | 0 | 11 | 0 |

* Both key orders passed on seven tours and nine buses. Of those, six tours and four buses failed the combined question. Changing option order left eight tour responses and 15 bus responses byte-identical.
* The first language in **all 32 explicit lookups** matched the first language listed in the evidence. No tour cell passed both lookups. On buses 12 cells passed both lookups and seven of those failed the combined question. Six pairs passed both destination lookups on both sides; zero passed the combined question twice. The two lookup responses were never byte-identical within a cell. Different wording can preserve the wrong association.
* With the evaluator supplying the applicable key after collection, that lookup passed 8/16 tours and 21/32 buses. Three bus cells passed all five component questions and all three also passed the original. No tour cell passed all five.
* **Post-hoc check:** all eight failures to report M's time occurred when the routes named K first and the timetable named M first. Every one reported K's 09:15. All other 24 replies gave M's correct time. The timetable itself was unchanged when only the route order reversed.

[Five answers alongside each original](observed/questions.jsonl) · [Whole-answer scores, paired counts and native timings](observed/questions.json)

## Scope, controls and uncertainty

Apple M4, two CPU threads, 3,072 positions, original frozen weights, no response-token limit, no retrieval change, no production intervention. The experiment supplied ranked text directly. It did not rerun the encoder or change a handset. Five of six rebuilt runtime library digests differed from the earlier build. The pinned source revision, checkpoint and all 40 replay arrays matched. The current digests are in the first lock.

The 133 original and 240 component requests each ran twice, with and without a full-vocabulary observer. All 373 pairs agreed on prompt and rank IDs, pieces, selections, EOG 7, text and V3 bytes. The observer checked 1,972 and 2,576 selections including stops. Unscanned native medians were 493.957 ms and 162.468 ms respectively. The host also ran computational replays during these collections. These timings include no process startup, retrieval, session finalization or HTTP. They are descriptive and unsuitable for comparing the two studies' speed. For separately measured first text, complete stream, JSON and transport see [the earlier live measurements](../MANIFOLD_RESULTS.md).

I designed and graded these fixtures. I reviewed complete text in hash order with grades, scores, targets and factor codes hidden. I sealed each sheet before scoring. A separate [reader](recount.py) checks the original bytes and counts, and a narrow English check written **after** grading reproduces all 373 marks. This is a consistency check by the same author. [Reproduction and evidence](REPRODUCE.md) include the exact locks.

**What remains open:** these experiments establish which changes controlled particular selections. They do not determine whether a representation of parity or time order exists elsewhere in the original computation. Asking another question changes the computation. Likewise, changing two language slots together cannot distinguish copying the first from avoiding the second. A discriminating test would vary each slot independently using a third name, and compare the resulting choices with a matched change in the source. Locating a particular attention head would require finer interventions than exchanging all projected keys and values at a layer. There is no demonstrated safe correction rule here. All four studies stopped at their specified tables.
