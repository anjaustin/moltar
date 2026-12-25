# Can passage evidence survive a change in LFM2's draft?

**Yes. The strict recovery test failed.** All 64 previously unreachable
answers became available. The new reader ranked 12 first and the
learned switch recovered five pairs. It also lost 31 of the 189
previously correct pairs. We kept this version experimental.

The decisive limit is in the information available at the switch.
With these proposals and four observed bits fixed, **none of the 65,536
possible tables** could recover even one of the 64 while preserving
the 189. The smallest cost was 18 previously correct pairs.

[Plan](PLAN.md) · [Math](MATH.md) · [Decisions](record/committed.json) ·
[Results](record/results.json) · [Independent checks](audit.json) ·
[Reproduce](REPRODUCE.md)

## RAW — the failure to explain

The [prior combination](../redteam/README.md) answered 302 of 787
questions correctly on the original passage. Adding a distracting
sentence broke 113 of those answers. On **64**, neither complete reader
nor any phrase shared by the passage and the new draft could earn exact
credit. The original answer was still in the passage.

Across all 113 losses, 94 changed drafts lacked the prior reply's exact
token sequence. Two of those contained another accepted answer. That
leaves **92** with no accepted interval in the draft. Restoring only
the earlier draft, keeping the extended passage and both new readers,
repairs 104/113, including **62/64**. This diagnostic uses the earlier
draft from the paired recording. No model receives it at inference.

Agreement is insufficient. On 72 extended passages the two old readers
and the shared phrase proposed the same literal tokens. They were right
46 times. On 22 of the 26 errors, that answer occurred only in the
addition.

The structural separation proposed in
[The prior should be a voice](https://entropywalker.substack.com/p/the-prior-should-be-a-voice-not-a)
and illustrated by [The Reflex](https://github.com/EntroMorphic/the-reflex)
motivated the test. The language result must stand on its own.

Both CoQA validation and [SQuAD Adversarial AddOneSent](https://huggingface.co/datasets/stanfordnlp/squad_adversarial)
validation had informed development. We inspected prior failures and
checked the data readers on these exposed panels. The new prediction
process used input columns and sealed recordings without validation
answers. The grader joined references after the actions were sealed.
There was no new test split. The previous whole-reply grader lowercases,
removes ASCII punctuation and English articles, and normalizes spaces.
CoQA uses the first turn and one reference per conversation; AddOneSent
uses the best exact match and best word F1 over each reference list.
Paired success requires exact answers on **both** versions.

## NODES — what the switches learned

The new MEM reader scores **every** contiguous sequence of words and
punctuation in the passage, including sequences across sentence breaks.
It sees the passage and current question. It has no draft, rival
answer, conversation history, source ID, pair ID or extension boundary.
The alternative reply remains the exact earlier combination of the
two readers, the shared phrase and the completed LFM2 draft.

We used [Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa)
training conversations in file order at revision
`0d9e9952f1ef6e5415492d3d84b5873259137e3c`.

* **Passage scoring.** On the first 5,760 first turns, the reader
  considered 338,473,592 intervals. It could locate a literal training
  answer on 4,594. It got 686 of those right before feedback, made 3,908
  updates with 739,723 net signed writes and froze 153,427 nonzero
  votes. Each mistake with a target rewards its features and penalizes
  the predicted features. Votes are
  summed over all post-turn snapshots, including turns without updates.
* **Preparing arbitration.** We rebuilt both older readers on the
  86,773 turns of that first block. Their predictions and credit
  records matched the original prefix byte for byte. The earlier
  preference and phrase rules learned from the 587 eligible completed
  prefix drafts. These copies supplied proposals on the final 1,439
  training conversations without learning from that block. Segregation
  is by conversation index: 182 tokenized passages and three
  passage/first-question pairs repeat across the cut. Four pairs occur
  when all earlier reader turns are counted.
* **Complete observations.** All 1,438 requested frozen LFM2-350M
  drafts ended naturally over 40,795 native decisions. Six controls
  and all 158 overlapping earlier drafts matched. There was no output
  token limit. We skipped the previously unfinished row 6734 and
  gave no arbitration credit on two reader cycles (6500 and 6898).
  Of 1,436 complete comparisons, 1,081 had two incorrect readers.
* **The choice.** On literal disagreement, four bits address a pair of
  counters: the earlier answer's source, presence of the MEM answer in
  GEN, the lead over the runner-up and the lead over the best occurrence
  of the earlier answer. The last two use upper medians from training
  disagreements. A missing rival counts as distant. Only an unequal
  whole-answer reward earns a vote. A strict MEM majority switches;
  ties and agreements retain the earlier answer.

The 1,097 disagreements gave median gaps of 30,977 and 189,672 in
summed vote units. The incumbent alone won 241 contests and MEM alone
won 137. Seven of the 16 addresses learned to switch. During evaluation
we restored the original full-data incumbent checkpoints and reproduced
their decisions on all 2,287 validation rows.

The candidate set, features, training schedule and four-bit grouping
were supplied. Signed scores and arbitration preferences were learned.
The implementation uses the earlier signed-vote primitives and switch
circuits with host code for observations, addressing, iteration and
recording. This is a host experiment. It changes no production setting,
model weight, retrieval result, session state or phone file.

## REFLECT — two different interventions

**Change the draft, keep the text.** For fixed passage and question
the input list of the MEM reader excludes GEN. Its [score equation](MATH.md)
therefore has the same value for any draft, including every prefix.
We checked the entire score stream against a C++ arithmetic variant
and a separate Python implementation. The latter rebuilt the training
features from the raw text, agreed on every training winner, runner,
target and update, and reproduced the full checkpoint. It matched
**193,311,143** saved scores, including calibration and the
question-disconnected controls.

We exchanged the recorded drafts in both directions on 787 pairs,
holding the receiving passage, question and two readers fixed. Replaying
the MEM inputs in reverse order reproduced **24,499,628/24,499,628**
scores byte for byte, with identical candidates and winners. Downstream,
731 observations changed, including 220 changes in whether GEN
contained the MEM proposal. The learned choice between the two paths
changed 213 times.

We also isolated that membership bit, holding the final rival and
gaps fixed. Replaying every generated prefix through the end signal
changed the tentative vote from its empty-draft value on 47/500 CoQA
and 141/1,787 external rows. This checks the growing stream of observed
GEN tokens. We did not read or intervene on hidden KV tensors or issue
any answer from an unfinished prefix.

**Change the text.** For all 737 original passages ending in a sentence
stop, every original interval kept its score after the extension.
The other 50 passages had a final sentence that grew under the reader's
tokenization. In those, 30,141 original scores changed. We compared
11,459,821 original intervals in all. Even if every score survives,
a new interval can win.

That happened on **12 of the 64**. MEM had the right answer on 24
originals. On 12 of those, the added sentence supplied a higher-scoring
wrong answer while every original score stayed fixed. The remaining
12 were correct on both sides. Across the full 787 pairs MEM lost
57 correct answers to the addition and repaired zero.

## SYNTHESIZE — which answers survived?

| Exact | CoQA /500 | Originals /1,000 | Paired originals /787 | Extended /787 | Both /787 | Kept /189 | Recovered /64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior combination | 189 | 366 | 302 | 224 | 189 | 189 | 0 |
| Independent MEM | 141 | 232 | 201 | 144 | 144 | 65 | 12 |
| **Learned switch** | **193** | **361** | **301** | **227** | **192** | **158** | **5** |
| Global preference | 189 | 366 | 302 | 224 | 189 | 189 | 0 |
| Reversed credit | 137 | 237 | 202 | 141 | 122 | 83 | 7 |
| Take MEM on omission by GEN | 135 | 222 | 190 | 143 | 133 | 81 | 12 |
| MEM with question disconnected | 65 | 39 | 31 | 31 | 31 | 13 | 5 |
| Earlier passage filter | 183 | 383 | 318 | 224 | 197 | 183 | 0 |

The learned switch gained 34 pairs, including ten of the 113 broken
pairs, and lost 31. It finished five pairs behind the [passage
filter](../redteam/README.md#which-parts-earn-their-place), with 38
wins and 43 losses in that comparison. It improved CoQA by 29 gains
against 25 losses. On all 1,787 external rows it gained 78 and lost
80, moving from 590 to 588. Paired and individual scores answer
different questions.

| Word F1 | CoQA | Originals | Extended | All external |
|---|---:|---:|---:|---:|
| Prior combination | 0.518950 | 0.489091 | 0.389307 | 0.445146 |
| Independent MEM | 0.395214 | 0.309610 | 0.236212 | 0.277285 |
| Learned switch | 0.520505 | 0.477918 | 0.371772 | 0.431171 |
| Earlier passage filter | 0.520704 | 0.510147 | 0.397935 | 0.460729 |

**New exposure to the distractor.** On extended passages the switch
increased answers found only in the addition from 157 to **202**.
All 202 were wrong. The prior combination and independent MEM agreed
literally 111 times, with 52 errors. MEM got none of the 26 false
three-way agreements in the earlier system right.

### Where the 64 went

| Stage | Count |
|---|---:|
| Exact interval exists | 64 |
| Exact interval among the first eight positions by score | 37 |
| Among the first four | 28 |
| Among the first two | 23 |
| Ranked first | 12 |
| Accepted by the learned switch and correct on both sides | 5 |

The rank counts use the best exact position, with repeated occurrences
counted separately. No rank or reference entered a switch. On 52
questions the right answer lost the MEM ranking; on seven more it won
the ranking but was rejected. The system switched 22 times on these
64 extended rows. On the other 17 switches both answers were wrong.
The blind control also got five pairs in this subset, two of them the
same as the learned switch.

### Why retraining this table cannot meet the goal

Only five of the 16 addresses contained any of the 12 correct new
proposals. Switching at each such address alone gives:

| Address | Recovered /64 | Prior pairs lost /189 | Training wins: prior / MEM |
|---:|---:|---:|---:|
| 0 | 1 | 20 | 26 / 1 |
| 1 | 2 | 25 | 42 / 2 |
| 4 | 3 | 22 | 17 / 4 |
| 5 | 1 | 24 | 40 / 10 |
| 13 | 5 | 18 | 30 / 33 |

The learned rule enabled address 13. Here the prior answer came from a
shared phrase, GEN omitted the MEM proposal, and both MEM gaps were
large. On extended questions overall this category produced 19 gains
and 21 losses. A single decision for that category cannot distinguish
the five desired recoveries from the 18 previously successful pairs
it breaks. Enabling another address cannot undo damage on a side that
was already correct. The [proof](MATH.md#can-any-table-meet-the-preservation-criterion)
and [enumeration](capacity.py) agree.

**Hindsight only.** Eight tables protected all 189 pairs. Their best
total was 196 and none recovered any of the 64. Without preservation
the best table reached 199. Choosing separately on each row with the
answers known would allow 270 correct pairs from these two proposals.
Those ceilings describe the current signals, proposals and exposed
examples. They give no general bound for a different reader or arbiter.

**Decision.** Keep the separate evidence path as a measured experiment.
Do not promote this switch. A next test should retain competing passage
answers and distinguish how each is supported by the question before
reducing a disagreement to a yes/no choice. The top-two count measures
the opportunity; it gives no evidence that a new selector can realize it.
No Motorola accuracy or latency measurement exists for this version.
