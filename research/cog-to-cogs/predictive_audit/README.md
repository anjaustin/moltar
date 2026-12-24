# How much does the evidence settle?

The [state allocator](../state-discovery/README.md) found the minimum on
every one of **1,064,960** complete observation trees in this comparison.
Yet **15,691 of the 16,384 binary trees** admit two or more different
rules of that minimum size. The [hidden-bit learner](../hidden-consequence/README.md)
also has a sharp limit: changing just one lesson can turn a complete
record of one historical rule into a complete record of another.

[Plan](PLAN.md) · [Comparison inputs](inputs.sha256) · [Trees](trees.json) ·
[One wrong lesson](noise.json) · [Consistency check](consistency.json) ·
[Application and device checks](ENGINEERING.md)

## RAW — four equally small rules

Reset gives 0. Either first event gives 1. Every word of length two or
three gives 0. These fourteen observations require at least three states:
reset and the state after two events both answer 0 but differ on the next
event, and after one event the answer is 1.

Here are two of the **four** smallest machines that agree on all fourteen
observations. Both start in A. Each entry gives the destination on the
indicated event.

| State | Answer | Circuit, 0 | Circuit, 1 | Other, 0 | Other, 1 |
|---|---:|---|---|---|---|
| A | 0 | B | B | B | B |
| B | 1 | C | C | C | C |
| C | 0 | A | A | A | C |

From C, each event can independently lead to either A or C. All four
choices give the required third answer. For `0010`, the circuit follows
`A → B → C → A → B` and answers **1**. The other machine follows
`A → B → C → C → A` and answers **0**. Either could have generated the
observations. A fourth event is the earliest possible disagreement.

## NODES — test every tree in two finite ranges

Each case starts from blank with reset output zero. We assigned every
possible binary labeling of all nonempty words through length three on
two ports, then through length two on four ports. This covers `2^14`
and `2^20` trees, respectively. The [comparison](trees.py) uses the
original gates and checks each intermediate layer, including reset.

* **Two ports.** A separate solver tries state limits in increasing
  order. It reads words in breadth-first order, tries every compatible
  transition and numbers states at first encounter. It never reads the
  circuit's differences, routes or tally. It counts all completions
  at the first feasible size and checks membership of the actual circuit
  machine. A free edge can choose any destination independently. Every
  state of a minimum machine must be reached by an observed prefix:
  otherwise we could remove the state and redirect the unobserved edges.
  Two distinct minimum tables in first-visit order cannot implement the
  same behavior, since equivalent states would permit a smaller machine.
* **Four ports.** For each of the five interior histories, list its
  answer and the four answers one event later. Distinct tuples require
  separate states. A leaf requires only its present answer; one more
  state suffices if that answer never occurred in the interior. We
  compared this count to the circuit and replayed every training word.
* **Signals.** Directly testing matching suffixes gave the same
  232,800,256 pair differences. All 28,737,536 routes selected the
  earliest compatible destination. Every allocated state was reachable.
  The 3,211,264 tallies and 25,526,272 replayed answers agreed. These
  counts include repeated prefixes across layers and trees. The literal
  site simulator also checked all 1,024 combinations of six training
  bits and four test bits on the small connected circuit.

| Minimum states | Two-port trees | Multiple smallest rules | Four-port trees |
|---:|---:|---:|---:|
| 1 | 1 | 0 | 1 |
| 2 | 12 | 0 | 240 |
| 3 | 332 | 110 | 18,225 |
| 4 | 2,623 | 2,211 | 247,650 |
| 5 | 7,252 | 7,206 | 749,700 |
| 6 | 5,336 | 5,336 | 32,760 |
| 7 | 828 | 828 | 0 |

The two-port solver counted 17,916,795 minimum completions in all.
Only 693 trees uniquely fixed a smallest rule. A [second count](partitions.py)
enumerated partitions of the seven interior histories. Of these, 403
respected deterministic transitions. For each possible assignment of
outputs it multiplied the number of valid destinations at each free
address. A state needed only at a leaf adds two free outgoing edges.
This method reproduced the digest of all 16,384 individual minimum
sizes and completion counts on both interpreters. We counted multiplicity
only for the two-port panel. Each observation tree has equal weight here;
this does not give a probability for naturally occurring tasks.

## REFLECT — change one lesson, keep the original teacher

The [second comparison](noise.py) reconstructed the 340 outcomes from
each of the 585 teacher tables. All clean fits matched all forty recorded
bits. For each position we inverted that answer alone and trained again
from blank. We read back the 340 answers and checked behavior against the
original teacher by exploring reachable teacher/reader state pairs.

| Length of changed word | Fits | Event selection changed | Table changed | Behavior changed | Reproduced all altered lessons |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,340 | 2,277 | 2,340 | 2,340 | 24 |
| 2 | 9,360 | 8,779 | 9,279 | 8,883 | 0 |
| 3 | 37,440 | 24,534 | 23,391 | 8,679 | 0 |
| 4 | 149,760 | 0 | 1,536 | 1,536 | 352 |
| **Total** | **198,900** | **35,590** | **36,546** | **21,438** | **376** |

The original behavior survived in 177,462 fits. A table changed without
changing behavior in 15,108 fits. All behavioral errors had a witness
within four events. In 240 cases an altered length-three answer first
changed a prediction at length four. The fourth layer can affect a
transition, but the event selector only reads the first three layers.

### Which mistakes could the evidence expose?

After the comparison a [scalar reconstruction](consistency.py) reproduced
the digest of all 198,900 fitted tables and event selectors. It separately
tested whether the changed observations could come from a machine with
at most three states. In a minimal machine of this size, every state is
reachable in at most two events. Equal current and four next answers
would make two same-colored states mergeable, since there is at most
one other state. Thus the five-answer tuples must identify the states.
We checked that there were at most three tuples at access words, and
that each tuple had a consistent successor tuple on each port. These
checks are sufficient too: the resulting closed table gives all 340
observations, including the last layer through the successors' next answers.

* **352** fits reproduced an altered record that was valid under the
  stated bound. A [direct comparison](test_predictive.py) of all pairs
  among the original 585 teachers found exactly 176 unordered pairs
  involving 112 teachers, each differing on a single length-four word.
  Both directions account for all 352 cases. The first pair in key order
  differs only on `1331`: the two answers are 1 and 0.
* **24** more fits reproduced the altered lessons but required more than
  three states. The circuit has four two-bit codes even though the clean
  training guarantee assumes at most three states.
* **21,062** fits reproduced neither the original nor the altered record.

## SYNTHESIZE — what a check can tell us

Counting states, fitting the observations and identifying the source
are three different tests. Replaying the lessons the learner received
would flag **198,524** mismatches. In 177,462 of those fits the original
rule survived. In 21,062 the learner matched neither record. A mismatch
alone cannot tell the learner which of these happened.

Of the 376 fits that passed replay, the three-state bound rules out 24.
The remaining 352 altered records each describe another legitimate
source. Distinguishing a truthful record of that source from a faulty
record of the original requires additional evidence or assumptions.
The circuit received no warning or correction.

These are controlled simulations under a supplied curriculum. The
extra computations are offline checks; they never chose a state or an
answer for the learner. The original studies, production application
and checkpoints are unchanged. An external replication remains open.

## Reproduction

Run from the repository root with Python 3.9 or later and assertions
enabled. The additional panels use only the standard library. No model,
device or existing `build/` directory is needed.

```sh
set -eu
S=research/cog-to-cogs
P=$S/predictive_audit
python3 -IBS "$S/replay_predictive.py" --check
shasum -a 256 -c "$P/inputs.sha256" "$P/audit.sha256"
python3 -IBS -m unittest discover -s "$P" -v
T=$(mktemp -d)
for panel in trees noise consistency; do
    python3 -IBS "$P/$panel.py" > "$T/$panel.json"
    cmp "$T/$panel.json" "$P/$panel.json"
done
python3 -IBS "$P/partitions.py"
```

The original six comparisons additionally require a registered Python
executable: `python3.12 -IBS research/cog-to-cogs/replay_predictive.py`.
The [engineering record](ENGINEERING.md) describes the separate physical
and application checks, failures, timing and local evidence requirements.

### Measured cost of the comparisons

The macOS process clock (`/usr/bin/time -l`) includes simulation,
enumeration, verification and output. The host was also running other
regressions. These are individual observations under different loads.

| Comparison | Python | Wall seconds | Maximum resident bytes |
|---|---|---:|---:|
| Trees and literal replay | 3.12.15 | 251.50 | 39,862,272 |
| Trees and literal replay | 3.9.6 | 175.45 | 40,206,336 |
| One wrong lesson | 3.12.15 | 5.15 | 26,165,248 |
| One wrong lesson | 3.9.6 | 4.21 | 24,739,840 |

The first host driver checked the system `python3` launcher against
the executable digest and stopped before running the 3.9 comparisons.
We resolved `sys.executable` and verified the actual Command Line Tools
binary against the original lock. Both versions produced byte-identical
trees, altered-lesson results and subsequent consistency checks.
