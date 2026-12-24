# How many distinctions must memory preserve?

**The switching fabric found the minimum number of predictive states
required by the observations without receiving the target state count.**
It could still have the wrong rule. With one layer of evidence left,
2,186 of 28,534 binary tasks had the right number of states and wrong
predictions on some future input. The final layer resolved all 2,186.

This is a local simulation. We supplied a learning rule, a complete
curriculum of short words, truthful binary outcomes, and storage sized
to the observations. The circuit selected the states and transitions.
It has no general signal that learning is complete.

[Frozen plan](PLAN.md) · [Input lock](lock.json) · [Switch circuits](tiles.py) ·
[Teachers](teachers.py) · [Run](run.py) · [Grader](grade.py) · [Results](results.json)

## RAW — one positive lesson forced eight new states

Consider a source whose answer becomes 1 after eight occurrences of
event `0`. Event `1` leaves its progress alone. The circuit receives
two input ports. Neither port is marked as the one to count.

| Evidence received | Positive answers in that layer | Selected states | First remaining error |
|---|---:|---:|---|
| Every nonempty word through length 7 | 0 of 254 total | 1 | `00000000` |
| Add all length-8 words | 1 of 256 | **9** | `000000000` |
| Add all length-9 words | 10 of 512 | **9** | None on any finite word |

The first positive example was `00000000`. A system that remembers only
the present answer would lump together the start and every prefix up to
seven zeros. But from seven zeros, one more zero is enough. From six,
it takes two. For any `i < j ≤ 8`, append `8 − j` zeros to both prefixes.
Only the longer one reaches eight. All those distinguishing answers are
already present at depth eight. This proves that at least nine states are
necessary. The learned nine-state machine reproduced every lesson.

At depth eight the learned rule sent an unobserved transition from the
new positive state back to reset. The ninth layer established how the
positive state persists. The number of states did not change.

### Interrupt the return signal

For each pair of histories, a switch records whether the same continuation
has ever given different answers. The difference between eight and seven
zeros goes back to the pair seven and six, then six and five, and so on.
We cut just the first return in that chain. The positive answer still
arrived at its original address.

| Condition after length 8 | Pair differences recorded | States selected | States reachable | Prediction on eight zeros |
|---|---:|---:|---:|---:|
| Intact | 1,004 | 9 | 9 | 1 |
| Positive label suppressed | 0 | 1 | 1 | 0 |
| All child reports cut | 510 | 2 | 1 | 0 |
| **One child report cut** | **997** | **2** | **1** | **0** |

The single cut eliminated exactly seven comparisons and redirected exactly
seven routes. The positive state remained allocated but unreachable. The
[signal audit](trace.json) lists the seven lost differences and the
actual state path in each arm. Cutting all reports and cutting this one
report left different internal knowledge despite identical final answers.

## NODES — what was learned and what was supplied

1. **Features.** Two histories need different memories when a shared
   continuation, possibly empty, has yielded different outcomes.
2. **Functions.** Compare the current answers and propagate evidence of
   disagreement backward along matching events. Route each history to the
   earliest compatible one. If no earlier one works, activate a new state.
3. **Fabric.** Each pair has a persistent difference bit. At a new depth
   the circuit receives only the additional labels. The old bits, new
   comparisons and child reports feed a fixed network of AND and XOR
   taps. A pulse passes earlier incompatible histories and stops at the
   first compatible one. An unclaimed pulse activates the history's own
   slot. Half adders tally the activated slots. State, input and routing
   pulses select the next state during prediction.

We supplied the meaning of a lesson, reset output zero, a complete order
of words by length then port, and the wiring that compares corresponding
continuations. An unobserved transition from a leaf defaults to reset.
The census bound is visible to the grader. The fabric sees no teacher
size, state identifiers, correct transitions or feedback from the grader.
Its allocated states can grow. Its physical capacity is finite.

## REFLECT — results and limits

### Binary census

We enumerated 524,288 labeled four-state tables with two input symbols,
initial answer zero and arbitrary remaining binary outputs. Removing
unreachable states and identifying identical behavior gave 1 constant,
12 two-state, 514 three-state and 28,007 four-state behaviors. Each had
a separate blank start and received the same sequence of questions.

| Longest training word | Answers received | Correct state count / 28,534 | Exact behavior / 28,534 |
|---:|---:|---:|---:|
| 0 | 0 | 1 | 1 |
| 1 | 2 | 13 | 4 |
| 2 | 6 | 810 | 64 |
| 3 | 14 | 15,467 | 2,968 |
| 4 | 30 | 26,202 | 16,651 |
| 5 | 62 | **28,534** | 26,348 |
| 6 | 126 | **28,534** | **28,534** |

Exact behavior means that exhaustive traversal of every reachable
teacher/learner state pair found identical outputs under all possible
finite continuations. The last snapshot also answered **3,652,352 of
3,652,352** unseen seven-event words correctly. Disconnecting the
backward reports left 13 exact behaviors and 2,405,140 correct answers.

Stopping at the first unchanged state count would have ended too early
on **21,467 of 28,534** behaviors. All of those stops underestimated the
state requirement. The comparison continued to its frozen endpoint.

### Previous four-port cases

The new learner recovered all 585 historical behaviors after the original
340 lessons. Among those, 464 had the right count but an incorrect rule
one layer earlier. All 2,396,160 length-six answers were correct after
five layers of training.

The [earlier boundary case](../hidden-consequence/README.md) had periodic
outputs `001` or `0010` indexed by the number of zeros. Both teachers
gave identical answers through length four. At that point the circuit
allocated three states to each and predicted 1 on `00000` in both.
After the fifth layer, it kept three states for the former, allocated
four for the latter and answered 1 and 0 respectively.

**One error remained in the learned transition rule.** For the four-state
teacher, a nonzero event after three advances should hold progress. The
learner instead returned to reset. Both choices fit every observation
through depth five. On `000100`, reset produced 1 and the teacher produced
0. The other errors were `000200` and `000300`. Repeating with each port
as the advance gave four exact behaviors out of eight and 12 wrong answers
in 32,768 held-out words. [All failures](trace.json) remain recorded.

### Larger memory demands

The same procedure received all 2,046 binary words through length ten for
18 tasks: a constant, eleven thresholds, and six delayed-output rules. It
matched the true state count on 16 and the full behavior on 15. Across
36,864 unseen length-eleven words it made 524 errors.

* To predict the fifth most recent bit, the selected counts at depths
  five through ten were **6, 10, 16, 24, 32, 32**. The last machine
  reproduced the rule on every finite input.
* For the sixth most recent bit it had established only **48 of 64**
  necessary states when the observations ended.
* The tenth-occurrence teacher needed 11 states. The circuit found all
  11 but missed the next positive answer. The eleventh-occurrence
  teacher was still indistinguishable from constant zero. Both yielded
  a single learned state and disagreed after eleven zeros.

Across the four clean panels, including reset snapshots, all 203,494
task/layer combinations reproduced their evidence. The grader checked
724,391 pairs of selected states against the original observations;
284,018 needed a nonempty continuation to show the distinction. These
are repeated measurements on related tasks.

## SYNTHESIZE — why the inferred number is minimal

Let `L` be the longest observed word and `y(h)` its answer for any
history `h` through that length. For `p` earlier than `q`, mark the pair
different when there exists a suffix `u` of length at most `L − |q|`
with `y(pu) ≠ y(qu)`. Comparing current answers checks the empty suffix.
Taking the OR of the differences for `px` and `qx` checks every nonempty
suffix, by its first symbol `x`. All earlier differences remain valid.

1. **Lower bound.** Every two selected histories have such a witness.
   A deterministic machine in the same state at both histories would
   produce the same answer after that suffix. Every consistent machine
   therefore needs at least the number of selected states.
2. **Destinations.** Write `r(q)` for the first compatible earlier
   history, or `q` itself. It is always selected. If an even earlier
   history were compatible with `r(q)`, it would also agree on every
   suffix available for `q`, contradicting the choice of `r(q)`.
3. **Upper bound.** From a selected history `p`, take event `x` to
   `r(px)`. This destination has at least as much remaining evidence as
   `px` and agrees on all its observed continuations. Induction on the
   remaining word length proves exact replay from reset. Unobserved leaf
   transitions cannot affect a training word. Thus the lower bound is
   attained. Newly observed differences can add states without removing
   an already witnessed distinction.

The proof needs the complete tree of truthful observations. It gives a
minimum over deterministic machines fitting those observations, even if
the true source has more states. It does not identify a unique rule.

For a true finite source with `m ≥ 2` minimal states, every state is
reachable within `m − 1` inputs. Group states first by output. Each
further suffix length either splits a group or leaves a stable partition;
the latter already captures all futures. Starting from two output groups,
length `m − 2` therefore suffices to separate all minimal states. Depth
`2m − 3` exposes their number and depth `2m − 2` covers their outgoing
transitions as well. This is a sufficient bound for an evaluator who
knows `m`. A learner with no such bound cannot certify completion from
finite labels alone: after any tested depth `L`, constant zero and a
source that first switches after `L + 1` zeros still agree.

### Cost and verification

The implementation reserves a slot per observed history and compares
every pair. For `N` histories including reset it stores `N(N−1)/2`
difference bits and exposes `N(N+1)/2` one-hot routing bits. At binary
depth ten those are **2,094,081 difference bits** and **2,096,128 routing
bits** for 2,047 potential slots. The schedule invoked 2,790,072 pair
comparisons over the ten updates per task. Discovering a small predictive
machine this way is expensive.

The sweep ran batched Boolean taps of the switching circuits and reduced
the one-hot reader to its unique addressed row. The archived site
simulator checked every tap on all 256 comparison inputs, four half-adder
inputs and 64 connected two-layer examples. The local comparison uses
40 sites, 35 ticks and 30 scheduled copies. The small connected circuit
uses 1,568 sites, 334 ticks and 1,556 copies. These are logical layouts;
the full matrices were simulated, with no device timing or energy claim.

The [separate recount](recount.py) generated minimal machines directly,
grouped actual teacher states by their observed futures, and reproduced
the [counts](recount.json), all routing digests, equivalence scores and
held-out error totals. The [signal audit](trace.py) used literal switch
observations and separately enumerated the witnesses for the late positive
label. Two Python binaries produced byte-identical results. Both checks
share a designer with the original study; independent replication remains
open. The circuits are outside production and the public benchmarks.

Run from the repository root with either locked interpreter. The
[replay tool](../replay_predictive.py) restores both original layouts in
a temporary directory and checks the generated bytes:

```sh
python3.12 -IBS research/cog-to-cogs/replay_predictive.py
```

The runner
verifies the input inventory and the exact Python 3.12.15 or 3.9.6 binary.
Different binaries need a separately identified trial. No external
package, model or network is required.

| Object | SHA-256 |
|---|---|
| [Pre-run lock](lock.json) | `8e4f41a28e2070933bd27a05ebfdcc7e6f7802638d376f0e32eafc7ee9adf630` |
| [Recorded results](results.json) | `467f2b5b40fbdfc0881e909bafa9a335694fb5c4b1cdf399fee1cd806bd4ae99` |
| [Recount](recount.json) | `54cf12599f4d17c380da227a3b244a9420f92d8dd4c572fff0376433bdbafd12` |
