# Learning to form an answer from a passage and a draft

**189/500 exact answers (37.8%), up from 133/500 (26.6%).** Word F1
rose from 0.3891 to 0.5189. The fabric found 81 answers both earlier
readers missed. It lost 25 correct answers. On every loss the correct
answer was unavailable as a phrase shared by the two texts.

The new bank alone scored **179**. Even perfect selection between the
two earlier replies could reach only 142. This is evidence that learning
where a phrase begins and ends can produce additional correct answers
from the same frozen generation.

[Precommitted plan](PLAN.md) · [Results](record/results.json) ·
[Hindsight analysis](analysis/limits.json) · [Reproduce](#reproduce)

## RAW — what was available

Use [Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa)
revision `0d9e9952f1ef6e5415492d3d84b5873259137e3c`. Reuse the full
ordinary LFM2-350M drafts from the [preference study](../choice/README.md).
That study requested training drafts only when two completed readers
received different exact rewards. Use all 745 natural completions in
their original order. Keep the context failure at index 6734 separate.
This sample is selected: one reader was always correct in training.

Use all 500 validation first turns without that selection. These are
**previously exposed development questions**, each with a single human
reference. Keep the original prompts, completions, grade definitions,
readers and model weights fixed. No new generator calls, output limits,
retrieval changes or phone measurements. A single passage is supplied
on each question.

## NODES — the learned score and the supplied decision

MEM marks every position of each word or punctuation token in the
passage. GEN supplies the draft separately. At each draft start, the
first word activates its matching positions. Each further word `w`
updates the candidate ends:

```text
ends ← (ends << 1) AND passage_positions[w]
```

An end survives precisely when the earlier interval ended one position
before it and the next token matches. This proves by induction that the
set contains all exact occurrences. An empty set cannot recover by
extending it. Each nonempty step offers the whole interval as an answer,
including intervals that can keep growing.

The [bank](interval_net.py) starts blank. Fifty categorical inputs
describe boundaries, surrounding words, character classes, question
opening, position, length, question overlap and possible extensions.
Each interval takes the sum of its active signed votes. Ties favor the
earliest start, then the shortest length.

The bank chooses before receiving the first human training answer.
On a mistake with an available literal answer, add a vote for the
first matching interval's features and subtract one for the selected
features. Shared features cancel. The frozen score sums all post-turn
snapshots: a change at one-based turn `t` contributes `746 − t` times.
Every feature moves by at most one per turn. The maximum absolute sum
of any 50 votes is bounded by `50 × 745 × 746 / 2 = 13,894,250`,
within signed 32-bit arithmetic.

| [Intact training](record/trained.json) | Count |
|---|---:|
| Drafts | 745 |
| Candidate intervals, counting start positions separately | 29,274 |
| Literal training answer available | 496 |
| Correct before teaching | 269 |
| Mistakes with an available target | 227 |
| Signed writes | 15,976 |
| Nonzero frozen votes | 5,072 |

The **routing rule is supplied**. If either complete reader reply
occurs in the draft, use the previously learned joint preference. In
the remaining cases use the new bank's interval, falling back to the
joint answer if the pool is empty. All 500 pools were nonempty.
The route kept a reader on 220 questions and used an interval on 280.
The bank evaluated 24,580 validation intervals. All eight conditions
were [committed](record/committed.json) before scoring.

The switch simulation uses [the original cells](../../generation/pulse.py)
for membership, signed sums, competition, credit changes and routing.
The host supplies tokenization, categorical observations, sparse storage,
wire shifts, execution order and reference grades. A separate literal
substring scan checked the interval boundaries. Integer sums, ordinary
argmax and explicit snapshot totals checked the scores, winners and
frozen weights. Those checks share feature construction with the switch.

## REFLECT — controls and transfer

`Alone` uses just the interval proposal. `Combined` applies the same
route in each row. F1 is the combined mean word score. The old joint
preference scored 133; the earlier fixed answer-only default scored 134.

| Condition | Alone / 500 | Combined / 500 | F1 |
|---|---:|---:|---:|
| Learned interval | 179 | **189** | 0.5189 |
| Blank votes, first available interval | 46 | 125 | 0.3564 |
| Longest shared interval | 49 | 130 | 0.4249 |
| Reverse the signed updates | 6 | 112 | 0.3130 |
| Keep only maximal runs | 148 | 174 | 0.4843 |
| All draft intervals, passage disconnected | 143 | 167 | 0.5067 |
| Use the next draft cyclically | 1 | 4 | 0.0160 |
| Withhold evaluated source from interval learning | 173 | 186 | 0.5071 |

Allowing internal boundaries gained 17 and lost two compared with
maximal runs. Using passage membership gained 38 and lost 16 against
the draft-only control. Substituting the next draft also changes which
reader replies match it. The control changes both parts of the route.

| Source, 100 questions each | Prior joint | Combined | Source withheld |
|---|---:|---:|---:|
| CNN | 21 | 32 | 30 |
| Gutenberg | 22 | 33 | 33 |
| MCTest | 41 | 49 | 48 |
| RACE | 22 | 37 | 37 |
| Wikipedia | 27 | 38 | 38 |

Only the interval bank was retrained in these folds. On the 465 stories
absent verbatim from training the main result improved from 127 to 178,
with 75 gains and 24 losses. A [post-run check](limits.py) found 236
questions whose story was absent and whose normalized reference never
occurred among the 108,647 training answers, checking both raw and
tokenized normalization. On those, exact matches rose from 52 to 73
(32 gains, 11 losses). The reference can still occur in the supplied
story and the draft. This check concerns CoQA training data only.

## SYNTHESIZE — where the 25 losses came from

On 280 questions neither reader reply appeared in the draft. Of those,
25 had a correct joint reply and 136 had a correct shared phrase.
**The sets were disjoint.** The bank selected 81 of those 136 phrases.
It had no way to reconstruct the 25 correct replies once the router
discarded them. Ten were “yes” answers and 15 were content answers.
In the other direction, the router kept an incorrect reader answer
on 20 questions where the bank proposed the correct phrase.

This gives a precise separation between the next two decisions. Holding
both proposals fixed, perfect routing could score `189 + 25 + 20 = 234`.
Holding the router fixed, perfect phrase selection could score
`108 + 136 = 244`. Both are **hindsight bounds**. The best available
answer across either old reader and any shared phrase would give 354.

All 81 gains were on questions where both old readers missed. The
745-draft training sample has **zero** examples of that outcome by
construction. It taught useful phrase boundaries but cannot measure
how often an interval should replace two incorrect answers. Learning
that decision needs observations sampled independently of reader success.

## Reproduce

Run the following from a checkout with Python 3.10+ and assertions
enabled. Only the standard library is needed.

```sh
D=research/cog-to-cogs/lfm2/interval
python3 -IBS "$D/verify_net.py"
python3 -IBS "$D/recount_interval.py"
python3 -IBS "$D/limits.py"
```

The first command checks 16,129 pairs of short sequences, all input
bits of the routing and intersection cells, 96 signed update cases
and 9,861 signed tournaments. Selected cases also run on the literal
tick simulator. The other commands check the pinned programs and
receipts, reconstruct routing, and recount the recorded numeric grades.
They require no model, device or dataset.

* `record/training.jsonl`: training row, source, and per-bank interval
  count, selected index, first literal target index or null, correctness
  before teaching, and write count.
* `record/actions.jsonl`: validation row, actual and shifted reader
  choices, pool size, then pairs of route and half-open draft indices
  in [arm order](recount_interval.py). Routes 0 and 1 select the span
  and answer-only reader; 2 selects the interval.
* `record/grades.jsonl`: row, shared and maximal reference availability,
  then exact and F1 for each interval proposal. Reader grades come from
  the [prior archive](../archive/outcomes.jsonl).
* `analysis/exposure.jsonl`: row, answer class (content, yes, no,
  unknown encoded 0–3), absence from training answers, and literal
  tokenized presence in the draft.

Full replay requires the [original recordings](../choice/REPRODUCE.md),
including `lfm2-train-01` and `lfm2-train-02`, and the pinned Python
3.12 environment. Use new output directories. Models, text and raw
generations stay local. Two complete runs reproduced all local and
exported files byte for byte.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/lfm2/interval
O="$B/lfm2-interval-repeat"
R="$B/lfm2-interval-public-repeat"
A="$B/lfm2-interval-analysis-repeat"
"$P" -IB "$D/learn_interval.py" train "$O"
"$P" -IB "$D/learn_interval.py" predict "$O"
"$P" -IB "$D/grade_interval.py" "$O" "$R"
diff -r "$D/record" "$R"
"$P" -IB "$D/limits.py" record "$A"
diff -r "$D/analysis" "$A"
```
