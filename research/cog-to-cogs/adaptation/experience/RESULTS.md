# External feedback: P0 results

[Overview](README.md) · [Locked design](freeze.jsonl) · [Protocol](PROTOCOL.md) ·
[Recompute](REPRODUCE.md) · [Machine-readable counts and transitions](results.jsonl)

## Two tests of 768 decisions each

Each test contains 32 numerical blocks. Every base question has two
partners: swap the two departure times, or change an unrelated time.
Four pairs of phrases per block also reverse which mention is current
while preserving the times. **Swap** and **stable** each require both
answers correct out of 256 pairs. **Direction** requires both original
answers correct across 128 opposite-role pairs. Withholding fails strict
accuracy. Cases share numbers within a block.

### Familiar phrases, new numbers

| Method | Right | Wrong | Withheld | Swap | Stable | Direction |
|---|---:|---:|---:|---:|---:|---:|
| All printed times | 742 | 26 | 0 | 238 | 246 | 122 |
| Full notice, local choices | 749 | 19 | 0 | 244 | 248 | 124 |
| Relevant sentence only | 768 | 0 | 0 | 256 | 256 | 128 |
| Require both readings to agree | 749 | 0 | 19 | 244 | 248 | 124 |
| First mention | 384 | 384 | 0 | 128 | 128 | 0 |
| Second mention | 384 | 384 | 0 | 128 | 128 | 0 |
| Empty bank | 0 | 0 | 768 | 0 | 0 | 0 |
| Text → position | 768 | 0 | 0 | 256 | 256 | 128 |
| Activation → position | 768 | 0 | 0 | 256 | 256 | 128 |
| All actions, text retrieval | 751 | 0 | 17 | 245 | 249 | 124 |
| Shuffled feedback | 82 | 12 | 674 | 15 | 26 | 0 |
| **All actions, both signals** | **754** | **0** | **14** | **249** | **248** | **124** |
| Explicit phrase reader | 768 | 0 | 0 | 256 | 256 | 128 |

The full policy recovered five of the 19 full-notice mistakes and withheld
14. It retained all 749 correct choices. Relative to the sentence alone,
it withheld 14 correct answers. Coverage was 98.18%.

### Phrases absent from feedback

| Method | Right | Wrong | Withheld | Swap | Stable | Direction |
|---|---:|---:|---:|---:|---:|---:|
| All printed times | 718 | 50 | 0 | 227 | 235 | 109 |
| Full notice, local choices | 732 | 36 | 0 | 234 | 240 | 115 |
| Relevant sentence only | 754 | 14 | 0 | 246 | 252 | 124 |
| Require both readings to agree | 729 | 11 | 28 | 231 | 240 | 115 |
| First mention | 384 | 384 | 0 | 128 | 128 | 0 |
| Second mention | 384 | 384 | 0 | 128 | 128 | 0 |
| Empty bank | 0 | 0 | 768 | 0 | 0 | 0 |
| Text → position | 192 | 0 | 576 | 64 | 64 | 32 |
| Activation → position | 384 | 0 | 384 | 128 | 128 | 64 |
| All actions, text retrieval | 184 | 0 | 584 | 59 | 60 | 29 |
| Shuffled feedback | 105 | 5 | 658 | 22 | 37 | 0 |
| **All actions, both signals** | **380** | **0** | **388** | **125** | **126** | **62** |
| Explicit phrase reader | 768 | 0 | 0 | 256 | 256 | 128 |

The full policy recovered four mistakes relative to full-notice ranking,
withheld the other 32, and blocked 356 correct choices. It withheld all
14 errors of the sentence-only reader along with 374 of its correct
answers. Coverage was 49.48%. These are descriptive observations on
synthetic text. Zero errors among delivered answers is no safety guarantee.

| Rewrite family, 192 each | Sentence right | Text retrieval, all actions right | Both signals right | Both signals withheld |
|---|---:|---:|---:|---:|
| Rescheduled from/to | 192 | 0 | 192 | 0 |
| Originally/currently | 189 | 184 | 188 | 4 |
| No longer | 192 | 0 | 0 | 192 |
| Replacement | 181 | 0 | 0 | 192 |

The last two families returned zero eligible neighbors on every query.
The other four deferrals came from tied actions disagreeing. The
position-only controls use verified roles without consulting either
ranking to choose an answer. The activation-only position reader still
requires a frozen model forward pass. The text-only position reader
requires only the words and verified roles.

## What did the feedback add?

On the 128 teaching cases the full-notice choice was correct 125 times,
the focused choice 128 times. The data contain only three examples of
an intervention repairing the full-notice choice. In the two tests the
winning actions were attributed to full notice 624 and 210 times, focus
130 and 170 times. An equally successful position action could still veto
an answer. Ties agreeing on a time go to the first listed action. These
counts do not identify a unique cause for each success.

Strict swap-pair gain in percentage points for the full policy over each
control. Brackets show the paired 95% block bootstrap interval; the four
phrase pairs are fixed. Each row uses the same numerical blocks.

| Control | Familiar | Rewrite |
|---|---:|---:|
| Full notice, local choices | +1.95 [+0.39, +3.52] | −42.58 [−45.31, −39.84] |
| Relevant sentence | −2.73 [−6.25, −0.39] | −47.27 [−49.22, −45.31] |
| All actions, text retrieval | +1.56 [0.00, +3.12] | +25.78 [+25.00, +26.95] |
| Text → position | −2.73 [−6.25, −0.39] | +23.83 [+22.66, +24.61] |
| Shuffled feedback | +91.41 [+87.11, +94.53] | +40.23 [+36.72, +43.36] |

**Decision: fail both panels.** The full policy needed zero errors, at
least 80% coverage, and strictly positive lower bounds over full, focus
and shuffled on each panel. The criterion for attributing an improvement
to activations across both panels also failed: the familiar lower bound
against text retrieval was zero. We retained the fixed settings.

## Structural checks and numerical audit

All 448 additional checks bypassed model scoring: 128 supported times, 64
missing routes, 64 conflicts and 192 required abstentions. Their grades
are separate from the 1,536 revision decisions.

The [primary file](records/signals.jsonl) holds 1,664 signatures and
8,320 scored continuations, including the 128 lessons. The
[audit](records/audit.jsonl) repeated 112 requests (560 continuations).
All 112 activation signatures and model preferences matched; all 96
audited test decisions matched. Four of 2,240 token scores exceeded the
absolute tolerance of 0.0001, all in the target-only reading of
[row 939](records/signals.jsonl#L941). Maximum difference: **0.118783**.
**Numerical acceptance failed.** All 148 parameter digests were unchanged.

In a [post-hoc diagnostic](drift.py) the two continuations for
`Bus 6986 will use 10:28 in place of 10:50.` reproduced the audit scores
in a batch of two and the original scores in a batch of 32. Replacing the
other inputs in the larger batch with copies of those two continuations
preserved the larger batch's states at the answer positions. Cross entropy
and gathered log softmax agreed exactly on the same logits. This isolates
a batch-shape dependence in this run; it does not identify the underlying
kernel. Both readings preferred `10:28`. [Numerical record](drift.jsonl).
No grade was replaced.

## Earlier lookup comparison, replayed separately

[Offline recount](lookup.py) of the two previously exposed prose panels,
limited to 1,536 present-route questions. Each Liquid decision uses
external matching on the archived candidate scores. The approximate
checker requires the route and time character masks to fit inside the same
sentence. The three-format decision requires matching to agree in prose,
time-first board and dispatch log. This retrospective comparison supplied
no teaching cases for P0.

| Method | Right | Wrong | Withheld |
|---|---:|---:|---:|
| One prose matching | 1,462 | 74 | 0 |
| Three formats agree | 1,385 | 6 | 145 |
| Approximate structural check | 1,530 | 6 | 0 |
| One matching + structural check | 1,456 | 0 | 80 |
| Three formats + structural check | 1,379 | 0 | 157 |
| Literal report reader | 1,536 | 0 | 0 |

The old task contained one time per statement. A rescheduling statement
contains two, which is why the new experiment tests whether feedback can
identify the current one.
