# Red team: can a distracting sentence take the answer away?

**Yes.** On 787 questions with two supplied versions of the passage,
the frozen system got 302 originals right. It lost **113** of those
answers after one sentence was added, recovered 35 other answers, and
finished with 224 correct. **189 pairs** were right on both sides.

The [previous selector](../choice/README.md) got 137 pairs right.
The improvement transferred. Two stronger interpretations failed:
the full set of passage features was unnecessary for the best paired
score, and agreement between the passage and the draft gave no guarantee
that the selected answer addressed the question.

[Plan](PLAN.md) · [CoQA](coqa/report.json) · [SQuAD](external/report.json) ·
[Independent checks](audit/checks.json) · [Reproduce](REPRODUCE.md)

## RAW — what was exposed

The [original 189/500](../interval/README.md) was on the first question
of each Stanford CoQA validation conversation, with one reference per
question. These data had already informed development. We kept the
original tests, recordings, model parameters and grading rules unchanged.

The separate challenge used the entire [Stanford SQuAD Adversarial
AddOneSent validation set](https://huggingface.co/datasets/stanfordnlp/squad_adversarial)
from [Jia and Liang](https://aclanthology.org/D17-1215/). Of 1,000
original questions, 787 have a second version with the same question,
the original passage as a prefix, and a distracting addition. All
787 pairs have identical reference lists. The other 213 originals
remain in the 1,000-question column. No test split was opened.

We inspected the input columns and pairing before fixing the challenge.
The [plan](PLAN.md) was hashed in the [native setup](audit/setup.json).
The frozen LFM2-350M, both CoQA readers and the fabric saw the original
prompt or reader input on each row. All **1,787** drafts ended at the
model's own end signal, across **43,690** decisions including endings.
Six control generations matched the earlier recordings. Neither reader
cycled. One extended draft had no shared interval; its combined route
kept the reader. [Main](external/committed.json) and
[additional](supplement/external/committed.json) actions were sealed
before loading the external references.

**Scoring.** Count a whole reply as exact after the existing lowercase,
ASCII punctuation, English article and whitespace normalization. Take
the best exact and word F1 separately over the supplied references. The
primary transfer measure requires exact answers on **both** sides of a
pair. This paired diagnostic is specific to the study.
The two 189s count different things. Questions within a title also share
material. All comparisons below describe these measured inputs.

## NODES — what actually transferred

The prior selector picks one of two complete reader replies using learned
votes on length and whether each reply occurs in LFM2's draft. A second
bank ranks all contiguous phrases present in both draft and passage.
The supplied final rule uses that bank if neither reader reply occurs in
the draft and a shared phrase exists. **The preferences and phrase
scores came from CoQA training.** The candidate rules, feature
definitions, tie order and final switch were supplied.

| Whole answers correct | CoQA /500 | All originals /1,000 | Paired originals /787 | With addition /787 | Both /787 |
|---|---:|---:|---:|---:|---:|
| Complete LFM2 draft | 5 | 21 | 20 | 14 | 10 |
| Span reader | 117 | 228 | 191 | 136 | 133 |
| Answer-only reader | 120 | 202 | 169 | 135 | 130 |
| Prior joint selector | 133 | 235 | 196 | 144 | 137 |
| Either reader, with hindsight on each row | 142 | 257 | 213 | 167 | 162 |
| Learned phrase alone | 179 | 329 | 272 | 205 | 168 |
| **Frozen combination** | **189** | **366** | **302** | **224** | **189** |
| Handwritten phrase shortcut | 153 | 353 | 288 | 211 | 178 |
| Retrained without word identities | 180 | 369 | 304 | 217 | 186 |
| Retrained without question features | 166 | 311 | 259 | 172 | 152 |
| Next question supplied to phrase ranker | 148 | 323 | 269 | 172 | 147 |
| All draft intervals at inference | 167 | 318 | 262 | 189 | 167 |
| Passage filters candidates only | 183 | 383 | 318 | 224 | 197 |
| All draft intervals in training and inference¹ | 193 | 338 | 279 | 205 | 174 |

All controls below the frozen combination reuse the same final routing
rule. The [reports](external/report.json) also score each proposal alone.
For the paired result the combination gained 88 and lost 36 against the
prior selector. It gained 39 and lost 18 against the phrase bank alone.
With only the first supplied reference, the comparison to the prior
selector was 112 → 155 pairs; with literal lowercase token equality,
141 → 184. Literal equality preserves articles and punctuation tokens;
joining tokens can change the spacing of punctuation, so the two
exact measures are not nested.

### Which parts earn their place?

* **Learning boundaries.** The shortcut picks the longest shared run
  of alphanumeric words absent from the question, earliest tie, then the
  first available interval if needed. It already reaches 178 pairs. The
  learned system gains 36 and loses 25 against it, a net **11**. On
  extended passages the shortcut has slightly higher word F1
  (0.391226 vs 0.389307). The entire 52-pair gain over the prior
  selector cannot be credited to learned boundary scores.
* **Passage features.** Keep the shared candidates but compute the
  left, right and maximal-match flags against the draft itself. This
  control uses the same 5,072 votes. It wins 14 pairs and loses six
  against the full system, reaching **197**. It ties on extended exact
  answers and improves word F1 on CoQA (0.520704 vs 0.518950), all
  originals (0.510147 vs 0.489091) and extended passages
  (0.397935 vs 0.389307). The CoQA exact count still favors the full
  system by six. These results separate passage membership from extra
  signals about how the matches extend.
* **Word identities.** The 22-field bank without word identities
  retains character classes, position, length, extension and question
  overlap. It learned 443 nonzero votes, finishing three pairs behind
  the full system. The separate 22-field bank without question features
  learned 3,299 nonzero votes and lost 37 pairs on net. LFM2 and both
  readers always receive the actual question.
* **A flaw in the cyclic control.** The next row contains the very
  same question for 513 of the 1,000 originals. We kept that planned
  control intact. Among the 487 originals where the ranker's question
  actually changed, exact answers fell 184 → 141. All 787 extended
  rows changed question in this control, and exact fell 224 → 172.
* **¹ A separate, exploratory control.** After seeing the CoQA controls
  we [specified](ADDITIONAL.md) a bank that sees the draft in both
  input slots in training and inference. The same 745 lessons now
  offer 539 literal targets instead of 496. With that change the
  [combined CoQA score](supplement/coqa/report.json) rises 189 → 193
  (23 gains, 19 losses; both get 159 literal). The bank alone scores
  178 vs 179. On the [external pairs](supplement/external/report.json)
  the original combination wins 25 and loses ten against this control.
  A CoQA-only decision to remove the passage input would have dropped
  15 pairs here. The generator and readers still saw the passage.

## REFLECT — where a correct answer disappears

We crossed three independently recorded inputs for each of the 787
pairs: LFM2's complete draft, the passage used by the phrase bank, and
the two reader replies. The question stays fixed. The reader match
bits and the route are recomputed after every exchange. Only the first
and last rows below represent ordinary runs. The middle rows describe
controlled substitutions.

| Inputs taken from the extended version | Exact /787 | Gained vs original | Lost vs original | Reply exclusive to addition |
|---|---:|---:|---:|---:|
| None | 302 | 0 | 0 | 0 |
| Readers | 300 | 9 | 11 | 1 |
| Passage | 301 | 0 | 1 | 5 |
| Passage and readers | 299 | 9 | 12 | 6 |
| Draft | 231 | 32 | 103 | 0 |
| Draft and readers | 226 | 37 | 113 | 62 |
| Draft and passage | 228 | 30 | 104 | 143 |
| All three | 224 | 35 | 113 | 157 |

The draft changed on 575 pairs, the normalized final reply on 387,
and the choice of reader versus phrase on 179. Among the **113 actual
losses**, changing the draft alone was sufficient to make 103 wrong.
It reproduced the same normalized wrong reply on only 29. Changing
just the readers broke eight of the 113; changing just the passage
broke one. These sets overlap. Four required a combination of changes.

**The added text can supply a compelling wrong answer.** On 157 extended
questions the whole returned token sequence appeared in the addition
and nowhere in the original passage. All 157 missed every reference.
These included 73 of the 113 losses: 42 delivered by the phrase bank
and 31 by the readers. This test measures literal sequence membership.
Which part of the text caused generation remains open.

### What could repair the 113 losses?

Give a hypothetical selector progressively more options on the extended
input. Count each loss at the first step that makes a correct answer
available. These are upper bounds with access to the references.

| First opportunity for recovery | Losses |
|---|---:|
| Choose between the prior selector's answer and the bank's actual proposal | 21 |
| Also allow the other reader's answer | 10 |
| Also allow any phrase shared by passage and draft | 18 |
| No correct answer in any of those choices | **64** |

A perfect final switch could recover at most 21 of these specific
losses. Across *all* pairs, allowing a perfect choice between those two
proposals on each side could reach 244. Adding both readers raises that
bound to 269; admitting every shared phrase raises it to 445.

### Attempts to invalidate the measurements

* [Independent scalar replay](independent.py) rebuilt the training
  sample from the pre-feedback reader commitments, all 227 updates,
  15,976 signed writes, the exact frozen weight digest, and the 500
  original decisions. The gain survives literal scoring: 113 → 159
  (68 gains, 22 losses). On the original measure it is 133 → 189
  (81 gains, 25 losses), with word F1 rising 0.389103 → 0.518950.
* [Input and scoring audit](forensics.py) reconstructed all 3,033
  native prompts and the reader input streams for 7,983 CoQA and
  1,787 external turns. The inputs matched the supplied stories and
  questions byte for byte. Every one of the 5,827 external answer
  offsets matched its text. The separate scalar path reproduced the
  main selections over 24,580 CoQA and 85,654 external candidate
  positions and all 6,296 crossed decisions. This checks recorded
  inputs, actions and scoring; the public files alone cannot establish
  model pretraining exposure or independently time-stamp the seals.
* **Overlap.** One tokenized CoQA story/question pair recurred in
  training. We excluded rows with any repeated tokenized question,
  repeated tokenized story or at least 80% of their distinct five-token
  sequences found in one training story. The CoQA result was 111 → 160
  on 416 remaining rows. No external question repeated a CoQA training
  question, but six original passages repeated verbatim. Requiring
  both sides to pass the overlap screen left 747 pairs: prior 126,
  combination 172, passage filter 176. The screen is a diagnostic;
  published scores still use all rows.
* **Concentration.** Across 48 titles, the combination beat the prior
  selector on 28, tied on 13 and lost on seven. Omitting any one title
  left a paired gain of 43–55. Against the passage filter the result
  stayed negative for all 48 omissions (−9 to −6).
* **Incomplete training observation.** Row 6734 remains excluded.
  Its one-token literal target is absent from its story. No draft
  could trigger a shared-phrase update there. Counting an extra
  no-update lesson would still add a copy of the live votes after
  lesson 704 to the time sum. That changed one proposed interval on
  each dataset: CoQA row 173 was routed to a reader; external row
  452 changed from one wrong reply to another. Exact counts stayed
  fixed. This argument concerns the original bank. It neither requires
  nor establishes a natural ending for that training draft.

## SYNTHESIZE — what to keep and what to challenge next

Keep the ability to form an answer beyond the two existing readers.
Keep the passage membership control as a baseline. The evidence for
extra passage-extension features is mixed. No alternative was promoted
or tuned on this challenge.

The 745 training drafts were selected when exactly one completed
reader was right. **Zero** training examples had two misses, yet every
gain over the prior selector on CoQA (81), the external originals
(162) and the extended rows (113) came from two misses. These data
cannot teach how frequently to replace two wrong answers. A future
routing experiment needs training observations sampled independently
of reader success.

The larger limit is availability. For 64 lost answers, changing votes
over the same candidates cannot help. A direct experiment would let
MEM retain candidate answers independently of what GEN writes, then
measure whether a changed draft can still erase a correct answer.
This study tested host-side extraction on public validation data.
It establishes no improvement to open-ended generation, unseen tests,
retrieval, handset accuracy or handset latency.
