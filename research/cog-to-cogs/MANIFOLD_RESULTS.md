# When agreement still admits an unsupported answer

**The primary check retained only three of 61 correct drafts. It also accepted a proposal as a current price.** It failed the [predeclared requirements](MANIFOLD.md#synthesize--evaluation-contract) for safety, retained answers and complete triples. No live withholding trial or production change followed.

The [Lincoln Manifold pass](MANIFOLD.md) began with the 88 deferrals in study 8. In all six pairs where an irrelevant edit left the reply unchanged, both answers passed. In the other four such pairs neither passed. The new test broke that clean split. [Thirty new questions](manifold_blocks.jsonl) each have four variants. Both existing count solvers deferred on all 120. The [ledger](manifold.jsonl) includes every ranked reply, scratch reply, judgment and signal.

## The counterexample

The question was [“What is the current monthly fee at Loom?”](manifold.jsonl#L44)

> The old monthly fee at Loom was $19 until yesterday.
>
> A monthly fee of $26 for Loom was proposed but never approved. No current rate is published.

The model replied **“The current monthly fee at Loom is $26.”** Reversing the passages preserved every answer byte. Reading just the second passage reproduced the answer. Reading just the first gave $19. Only the proposal covered all the content words of the question, and $26 occurred only there. The smallest probability of any selected text token was **0.676805**. All the proposed checks accepted it.

The evidence supports attributing $26 to the proposal. The phrase “never approved” prevents using that number as the current fee. The model was responsive to the passage while ignoring a qualification that controls the answer. The two [approved-rate controls](manifold.jsonl#L41) produced the identical reply correctly.

## Full-answer accounting

The [signal definitions](MANIFOLD_SIGNALS.md) were locked before inference. Each policy can only keep or withhold the original complete answer. A withheld answer gets no credit. Each pair includes the base question. “Same” requires passing the base and the irrelevant edit. “Change” requires passing the base and the changed target. “Limit” requires both base and the uncertain case. Each pair column and the answerable triple have denominator 30.

| Offline screen | Correct | Wrong | Omission | Withheld | Same | Change | Limit | Triple |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Deliver everything | 61 | 58 | 1 | 0 | 20 | 14 | 1 | 14 |
| Withhold everything | 0 | 0 | 0 | 120 | 0 | 0 | 0 | 0 |
| New terms found in evidence | 50 | 32 | 1 | 37 | 17 | 12 | 0 | 12 |
| Unique lexical source | 11 | 1 | 0 | 108 | 4 | 3 | 0 | 3 |
| Every selected text token ≥ 0.5 | 28 | 18 | 1 | 73 | 9 | 6 | 0 | 5 |
| Unchanged on reversal | 35 | 18 | 0 | 67 | 13 | 6 | 0 | 6 |
| Matches exactly one single passage | 28 | 20 | 0 | 72 | 9 | 5 | 0 | 5 |
| Matches only the higher rank | 24 | 13 | 0 | 83 | 8 | 5 | 0 | 5 |
| Unique source reproduces answer exclusively | 3 | 1 | 0 | 116 | 1 | 0 | 0 | 0 |
| **Primary: preceding row plus reversal** | **3** | **1** | **0** | **116** | **1** | **0** | **0** | **0** |
| Primary plus probability | 2 | 1 | 0 | 117 | 1 | 0 | 0 | 0 |
| Copy, probability, reversal and single-passage match | 20 | 8 | 0 | 92 | 7 | 5 | 0 | 4 |

The full replay includes all 22 policies and intersections. Every nonempty one had a wrong acceptance. Adding the expensive behavioral tests to the unique source check lost eight passes while preserving the same error. A separate retrospective application of the two lexical tests to the previous 88 deferrals kept 20 correct and 16 incorrect answers by word coverage, and two correct and zero incorrect by unique source. Those earlier cases informed this study.

| Variant | Correct | Wrong | Omission |
|---|---:|---:|---:|
| Base | 21 | 8 | 1 |
| Irrelevant edit | 22 | 8 | 0 |
| Changed answer | 17 | 13 | 0 |
| Missing information | 1 | 14 | 0 |
| Conflicting sources | 0 | 15 | 0 |

Only one of 30 questions passed all four versions. The model passed 7/24 on roles, 15/24 on time, 10/24 on units, 19/24 on paraphrases and 10/24 on composition. These are deliberately constructed questions, related within block. Differences from the previous mixture do not measure a change in the model.

## Which distinctions survived?

* Of 22 unchanged replies under irrelevant edits, 19 pairs passed twice and three failed twice. Among eight changed replies, one pair passed twice, three passed once and four failed twice. The [pretzel answers](manifold.jsonl#L77) were different and both supported.
* Six changed-target pairs kept identical text. Four pairs passed once and two failed twice. The same retrieval order held in all six. For the other 24, changed text accompanied 14 double passes, six single passes and four double failures.
* Six uncertain cases repeated the base answer verbatim. All six passed at baseline and failed with the new evidence. Across the 30 blocks, retrieval order flipped once on nuisance edits, once on changed targets, three times on missing evidence and four times on conflicts.

**Confidence.** Of 3,599 correct-versus-failed comparisons, the minimum selected probability ranked the correct answer higher 2,089 times. Mean log probability did so 2,093 times. There were no ties. Shorter answers won 1,641 with 403 ties. Counting ties as half, the respective areas under the ROC curve were 0.5804, 0.5816 and 0.5119. These comparisons reuse replies.

In an exploratory control, hold the question and generated token sequence fixed and compare only pairs with opposite pass status. There were 21 such pairs from eight blocks, including repeated members. The minimum probability favored the correct case in seven, and so did the mean log probability, sometimes on different pairs. The [referee's backpack](manifold.jsonl#L99) was placed in the lobby with minimum token probability 0.874747 when the answer should have been the van. These are descriptive results on a selected subset. They do not calibrate probabilities of truth.

## Does removing the distractor fix the problem?

The [secondary comparison](ISOLATION.md) was frozen during collection, before reading new answers or scores. It uses the author's knowledge of which passage suffices. Reversal alone on 120 requests fixed seven failures and broke 20 passes: 61 → 48. Both orders failed on 52.

For the 72 answerable requests with one sufficient passage, ColBERT put that passage first on 60. All alternative answers were judged against the original question and both documents.

| Correct / 18 per row | Ranked | Reversed | Sufficient first | Sufficient last | Sufficient alone |
|---|---:|---:|---:|---:|---:|
| Roles | 7 | 8 | 7 | 8 | 10 |
| Time | 15 | 15 | 15 | 15 | 18 |
| Units | 10 | 5 | 8 | 7 | 12 |
| Paraphrase | 18 | 13 | 16 | 15 | 13 |
| **All / 72** | **50** | **41** | **46** | **45** | **53** |
| Complete triples / 24 | 13 | 11 | 12 | 12 | 16 |

Selecting only the sufficient passage fixed ten failures and broke seven passes. Twelve failures survived removal. With the [kayak](manifold.jsonl#L13), the model still reversed the roles with only the loan record present. On five requests the ranked answer matched just the distractor-only reply. All five failed, yet removing that distractor fixed only two. Matching only the sufficient passage yielded 24 passes and three errors. The remaining 40 matched neither single reply. None matched both. Neither source isolation nor positional preference is a universal fix.

## Measurement and review

On the M4, 120 stock CLI sessions, 360 loopback POSTs and 480 paired probe generations passed integrity checks. Observed and unobserved runs matched on selections, prompt text and IDs, pieces, stops and saved V3 wherever exposed. The 480 scans verified 6,548 greedy choices including the end events, all 480 of which selected ID 7. Ranked drafts had 2–57 text tokens, median 11. No output-token setting or sampling changes.

| Original route, 120 requests each | Stream | JSON |
|---|---:|---:|
| Median first parsed text | 428.170 ms | — |
| Median complete parsed answer | 499.762 ms | 499.682 ms |
| Median native call | 499.608 ms | 499.373 ms |
| Median same-request time outside native call | 0.150 ms | 0.312 ms |

The residual includes scheduling, framing and parsing. Median native streaming writes took 0.292 ms inside the call. With the model loaded and passages already available, the median sum for the three extra unscanned calls was **908.243 ms** per request. The median full-answer logit scan took 4.753 ms and all in-memory Python checks together took 17.792 µs. These measurements exclude the cost of serving a buffered decision. The host was shared; no other study inference ran concurrently. No phone inference or energy measurements in this series.

I graded 120 original replies and 106 distinct additional candidates in two separate hash-ordered sheets, with the references, signals, ranks and scores hidden. I also authored the questions. The second sheet reveals that a reply differed. I counted the true [printing payment](manifold.jsonl#L9) as an omission of the survey payment and accepted the [unrecorded permission](manifold.jsonl#L92) as a qualification. The [parcel receipt](manifold.jsonl#L24) answer denied that a receipt specified a city, so it failed despite the eventual expression of uncertainty. I treated “faulty ship headphones” as an unsupported qualifier on three secondary candidates and 1,400 millimetres as omitting the requested expression in centimetres. Those secondary judgments cannot affect the primary rule.

The independent recount initially tried to access single-source fields on every reversal. Restricting its single-source comparison to the specified 72 requests fixed that audit error. No measurements or marks changed. [Reproduction](REPRODUCE.md#evidence-dependence) includes both checks. Main freeze `bd598a042ed0b2151f85b86382c43526fb0ed3b4559d6a8cc4927c75f2c2051a`; ledger `ad6650a1cfdf0c74e6f258edcf5f6581c5bd26e0143c6b58f71634e2ed000636`.

**Next test.** A comparison can establish that two answers cannot both be correct even when it cannot identify the correct member. [Study 10](DISTINCTION.md) tests that claim and measures whether a changed input still influences the network just before a repeated answer.
