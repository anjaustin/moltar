# Learning when to trust a complete answer

**The switches learned the earlier match rule exactly.** They made the
same 500 decisions as the supplied rule, gaining 14 exact answers and
losing none against the span reader. Adding relative length gained six
more and lost four. The combined result, 133, was one below the previous
fixed rule with the opposite default.

[Plan](PLAN.md) · [Completed observations](bounds/observed.json) ·
[Four-case check](bounds/results.json) · [Source control](transfer/results.json) ·
[Replay](REPRODUCE.md)

## RAW — commitments before teaching

Use the first question in each of the 7,199 training conversations from
[Stanford CoQA](https://huggingface.co/datasets/stanfordnlp/coqa), revision
`0d9e9952f1ef6e5415492d3d84b5873259137e3c`. The [two readers](../../integration/dialogue/direct/README.md)
were still learning when they committed these answers. Use their final
frozen states on all 500 validation first turns. These are previously
exposed development questions with a single reference each.

Both readers were right 389 times and both missed 6,058 times. Only
the span reader was right 411 times; only the answer-only reader was
right 341 times. At least one reader cycled 127 times, including six
unequal grades. The circuit requested ordinary LFM2 drafts for the
746 completed pairs with different rewards. All other comparisons
contribute zero to the preference update. This selection precludes
estimating absolute accuracy from the training drafts.

**Context failure.** The original three workers completed 732 requests
after reproducing six old validation controls. Training row 6734 reached
the native diagnostic context boundary. We kept that run, used the
[model's own context capacity](natural.c) in a separate replay, compared
the original and larger contexts in parallel, and recovered the other
13 replies. Three repeated training controls agreed. At 6734, the 479
prompt tokens left 2,594 next-token decisions through position 3,072.
Both contexts agreed on all of them. The last 2,577 alternated between
two tokens. That observation alone cannot prove an infinite loop.

The [completed-only replay](observed.py) uses 745 natural endings and
18,359 native decisions including end signals. It gives row 6734 no vote.
The [separate certificate](certificate.py) retains its known rewards and
lengths and branches over **all four** possible draft-match observations.
Every branch gives the same learned policies and decisions as omission.
No partial response is graded. The branches can differ in counts,
reversed policies and shifted-feedback controls.

## NODES — what the switches learned

At each address store two 13-bit counters. A completed, unequal
training comparison increments the winning side. Choosing right on
that address changes exact matches by `right − left`. Each address
affects a disjoint set of choices, so selecting right only for a
positive difference maximizes the training score. Ties go left.
The circuit supplies the observation space, vote mechanism and tie
order. Feedback supplies the preferences.

| Draft contains | Span wins | Answer-only wins | Learned choice |
|---|---:|---:|---|
| Neither | 92 | 70 | Span |
| Span only | 250 | 17 | Span |
| Answer-only only | 20 | 199 | Answer-only |
| Both | 49 | 48 | Span |

These are the 745 observed differences. The one-vote margin when both
match matters: reversing one of the 49 span wins would change this
entry. The joint table tolerated each single credit reversal and every
single match-pair substitution in all four branches
([influence check](bounds/influence.json)).

All four banks together use 20 counter pairs, 520 state bits, and
20 frozen decision bits. The [circuits](preference.py) operate on
postings, lengths, end flags and rewards. GEN's draft stays separate
from the source. A readable word or punctuation token has to match
literally after lowercasing. Scoring normalization is applied separately.

## REFLECT — complete validation answers

| Choice | Exact / 500 | Word F1 | Gained / lost vs span | Exact / 465 fresh stories |
|---|---:|---:|---:|---:|
| Span reader / learned global | 117 | 0.3491 | 0 / 0 | 111 |
| Answer-only reader | 120 | 0.3548 | 25 / 22 | 115 |
| Learned relative length | 127 | 0.3615 | 15 / 5 | 121 |
| Learned draft matches | 131 | 0.3812 | 14 / 0 | 125 |
| Learned matches and length | 133 | 0.3891 | 20 / 4 | 127 |
| Earlier fixed answer-only default | 134 | 0.3926 | 24 / 7 | 128 |

All 20 gains and four losses of the joint rule were on passages absent
verbatim from training. The learned length rule always picked the
shorter reply, with ties to the span reader. The match and joint rules
both recovered 29 of 30 available exact answers on the 66 questions
with a unique match.

* The [independent enumeration](check_choice.py) checked 2 global,
  8 length, 16 match and 4,096 joint rules. Their validation maxima
  with hindsight were respectively 120, 127, 135 and 135. Even a
  question-by-question oracle could only reach 142.
* Wrongly pairing drafts with questions across all 499 cyclic shifts
  gave 116–118 exact for match and 126–128 for joint. Reversing the
  training rewards gave 106–107 and 104. Across all 745 nonidentity
  rotations of the 746 rewards, 16–21 rotations tied the intact match
  result and zero or one tied the joint result, depending on the
  withheld observation. None exceeded either. These overlapping
  rotations are descriptive controls.
* Removing the evaluated source's training contributions from the
  preference switch, one source at a time, gave 132 exact for match
  and 134 for joint. The joint switch changed 33 decisions, gaining
  one and losing none. Word F1 fell to 0.3879. The underlying readers
  still had their ordinary training.

## SYNTHESIZE — when both answers miss

On the 358 joint misses the [availability calculation](bounds/spans.json)
found the reference in a passage interval on 276, in a draft interval
on 233 and in the **same literal token sequence** on 212, allowing
normalization after joining the selected tokens. Only 149 were available
as maximal shared runs. The other 63 require choosing a boundary inside
a longer match. On the 212 solvable cases the median number of distinct
normalized alternatives was 20.

Across all 500 questions, 316 had such a shared interval. Pairing each
draft with the wrong passage and reference gave at most six across the
499 shifts. This is a hindsight diagnostic. The two existing readers
and the preference switch cannot emit an additional phrase. The
[interval experiment](../interval/PLAN.md) tests whether that action
can be learned. No production code or phone behavior changed.
