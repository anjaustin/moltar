# Can the fabric learn how it learns?

## RAW

Every earlier language learner let the fabric change *what* an address
remembers. The designer fixed everything else. In
[plasticity](../plasticity/PLAN.md) each address stores its most frequent
successor, is written on every outcome, offers exactly that value, and
changes its route through a supplied nine-switch transaction. In
[attention](../consequences/attention/README.md) the designer also fixed
which proposals exist. A [replay of all 2,136,211 training
events](../../../../build/cog-to-cogs/wikitext2-proposals/counts.json)
found that 1,513,011 of 1,628,522 nonblank misses had no correct
proposal available to the selector. In 816,777 of them the input and
outcome had already been observed together.

No earlier experiment asked whether the rule that changes the fabric
can itself be changed by experience.

## NODES

Train from blank, in order, on the pinned raw WikiText-2 training tape.
The only feedback is the next unit. One pass. No validation enters
training.

**Supplied.** The local switch rule, AND/XOR switch pairs, the address
tree with its existing split-and-redistribute rule, sparse addressed
storage, the clock and exact cycle detection. Each address can keep
three statistics of its own outcomes: the most frequent (`MODE`, first
observed wins ties), the most recent (`RECENT`), and the most frequent
among outcomes that the value entering the address missed (`ERRMODE`).
The last is a write gate: only missed events write it. `RECENT` and
`ERRMODE` are written online and are not redistributed when an address
opens. A root address has no entering value, so every outcome counts as
missed and `ERRMODE` equals `MODE` there.

**One transaction, two levels.** At each address on the current path,
in order from one input of history to the deepest available:

1. The candidates are the value inherited from shorter histories, then
   `MODE`, `RECENT` and `ERRMODE`. A candidate with no value is absent.
2. Each candidate has a score at this address and a score in its
   situation class. A class contains whether the address is a root, the
   bit width of its visits and the bit width of its support for the
   inherited value. Classes hold no unit identities.
3. Select the address score if one available candidate leads every
   other by at least 2. Otherwise select the class score under the same
   rule. Otherwise select the default: the inherited value, or `MODE`
   at a root.
4. The selected value becomes the answer of this address and enters
   the next one.

After the outcome arrives, every candidate whose value equals it
receives one count at both levels, provided the available candidates
held at least two distinct values. A joint miss awards nothing.

**Learned.** Every count: what each address remembers, and which
source each address and each situation class reads.

**Not learned.** The candidates, their write gates, the class
definition, the credit rule, the margin of 2, the precedence of address
over class, the default and the tree growth. This fabric does not
invent a learning algorithm. It learns which of four ways of using its
memory work where.

## REFLECT

Predictions recorded before training. Each is falsifiable.

| # | Prediction | Falsified if |
|---|---|---|
| 1 | Learning which source to read improves next-unit prediction over the same fabric with every score held at zero. | Paired net is zero or negative on nonblank validation units. |
| 2 | Address-level scores contribute beyond class-level scores. | `learned` minus `pooled-only` is zero. |
| 3 | Class scores are content independent, so they transfer: carried into blank content on the second half of training rows, they change online hits. | Net is zero. Direction is the result and is reported either way. |
| 4 | The fabric selects `RECENT` or `ERRMODE` for some validation decisions. | Neither is ever selected. |
| 5 | A run on the first half of rows ends in the state the full run holds at that row. | State hashes differ. |

Arms, all from blank unless stated. `HALF` is 18,359 of 36,718 rows.

| Arm | Policy scores written | Rows |
|---|---|---|
| `learned` | address and class | all; state hashed at `HALF` |
| `blank` | none | all |
| `pooled-only` | class only | all |
| `half` | both; state saved | 1 to `HALF` |
| `second-blank` | both | `HALF`+1 to end, blank start |
| `second-carry` | both | `HALF`+1 to end, `half` class scores loaded |

Prediction 3 compares `second-carry` with `second-blank` on the same
rows. The `learned` run's hits after `HALF` show continuation with both
levels and all content.

## SYNTHESIZE

Seal every arm before scoring. Score nonblank validation units with the
[original protocol](../plasticity/evaluate.py): all rows, every unit,
the same eight-word prompts, free generation with no length cap that
stops on END, a missing answer or an exact repeat of the state needed to
predict. Report paired gains and losses. Cite the earlier nine-switch
learner for context only; it has different pathways. Freeze the margin,
class, candidates and arms after the first validation score. Record any
later code change with its reason. Keep the official test split
reserved.
