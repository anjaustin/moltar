# Reproduce the generation experiments

From the repository root, Python 3.9+ with assertions enabled:

```sh
G=research/cog-to-cogs/generation
python3 -IBS "$G/language.py"
python3 -IBS "$G/scores.py"
python3 -IBS -m unittest discover -s "$G" -v
```

The first command needs only this directory and the archived
[cellular](../../../archive/research/ca_routing/fabric.py) and
[timed-copy](../../../archive/research/ca_routing/learn.py) modules. The
second requires `build/cog-to-cogs/bedrock-evidence.zip`, or pass the
ZIP path as the sole argument. It also checks the
[published ledger](../bedrock/observed/binding.jsonl). The tests skip
two archive checks if the default ZIP is absent. No handset, model,
network, inference runtime or third-party Python package is used.

The [plan](PLAN.md), executable sources, two cellular files and ledger
are pinned in [inputs.sha256](inputs.sha256). Verify with
`shasum -a 256 -c inputs.sha256` from this directory. The [tests](test_generation.py)
check these pins and both exports byte for byte.

| Object | SHA-256 |
|---|---|
| Input manifest | `d276ca013354a930f7aa7950849bd6fbd71121b5c2043c380d1a7c02fdb1b036` |
| [language.json](language.json) | `d052fc58a599c8e5353009483cac23cf9fdb81fd3d5bcf50a4ef6a7b4ca67273` |
| [scores.json](scores.json) | `c55c84c31307e828b88d7e1183f8c8e521d4705a5722818ef7416ee586b803f7` |
| Original bedrock archive | `c9b51a6ba8d1758f91a15b5cbb0fc9edc0b19db96cf94335ae10a000fab3e3e8` |
| Original `binding/logits.f32` | `6e68861b27a9c771d6a5f2838cdbe0d260d032ccb54759129eb9ca6bf548a60d` |

The model reference is the [frozen GGUF](../../../README.md#checkpoints),
SHA-256 `8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796`.
The original `bedrock/freeze.json` records its tensor directory and
llama.cpp revision `2cce9fddb7064da34bf69a8539cebd8032713011`. The
[original study](../bedrock/REPRODUCE.md) describes how those observations
were acquired. This analysis uses the stored output of that neural computation.

## The circuit boundary

A horizontal pair of sites starts blank. At the left site inject `a`,
then `b`, then `1` on successive ticks. Each activation leaves by the
currently selected exit and flips the switch. Initially the exit is north.

| `a` | `b` | Right site active at tick 2 | Right site active at tick 3 |
|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 |
| 0 | 1 | 0 | 1 |
| 1 | 0 | 0 | 1 |
| 1 | 1 | 1 | 0 |

At tick 1, `b` can leave east exactly when `a` arrived. At tick 2,
the unconditional pulse leaves east exactly when one of `a,b` arrived.
Those departures reach the right site one tick later. XOR with `1`
implements NOT. AND and NOT can express OR by De Morgan's law. A finite
truth table can therefore be encoded by taking the OR of the AND terms
for the rows where its output is one. A separate circuit per output
bit suffices, given constants and enough delay and fan-out. This existence
proof can require exponential space. It is no prescription for building
a neural network efficiently.

[pulse.py](pulse.py) assigns a distinct pair to each gate and schedules
copies from earlier observations to later input ports. `literal` runs
the archived per-site simulator on a fresh field and checks **every
gate tap** against the batched computation. `run` evaluates the two
derived Boolean expressions in parallel across cases packed into Python
integers. The large sweeps use this second execution method. The host
implements time, copies, input/output, circuit invocation, and storage
between calls. No bare rectangle or phone executed the whole study.

| Circuit per call | Sites including inputs | Logical ticks | Scheduled copies | AND taps | XOR taps |
|---|---:|---:|---:|---:|---:|
| Training update | 8,058 | 140 | 7,396 | 1,637 | 2,061 |
| Choose feature | 424 | 286 | 390 | 57 | 138 |
| Generate one token | 4,886 | 242 | 4,236 | 696 | 1,422 |
| Compare two scores and carry the winning ID | 1,270 | 708 | 1,172 | 144 | 442 |

These are counts of this particular circuit layout. Each pair has one
clock launch and two incoming copies. Its unused departures are discarded.
The figures exclude external storage, memory traffic, orchestration and
text conversion. They are neither minima nor measurements of device time
or energy.

## Training and free generation

1. The fixed whitespace codec reserves ID 0 for end, 7 for start. Each
   word takes three bits. There are 16 possible contexts: the latest
   ID plus one bit from its predecessor. The initial extra bit is zero.
   A [training step](language.py#L48) increments one of 128 five-bit
   counters, and adds the old count of *other* successors of that context
   to an eight-bit score. At most 18 observations give at most 153
   unordered pairs. No counter can overflow on a declared input.
2. Run that update for all four feature candidates. The [selector](language.py#L68)
   compares the scores and keeps the earliest minimum. This is a discrete
   training objective. Separately, normalizing the observed counts for
   any one context maximizes its categorical training likelihood.
   A direct count of conflicts with each previous example checks every
   cumulative score. Direct frequency counts check every final parameter.
3. The [decoder](language.py#L81) reads the addressed row of counts, selects
   an ID, propagates the chosen bit of the old ID and signals end on 0.
   The low draw takes the smallest maximal ID; the high draw takes the
   largest. Before sampling, for every observed row and token `i`,
   require `2 × count[i] = row_total × number_of_draws_selecting[i]`.
   This implements the intended probabilities exactly on this domain.
   An unequal 2:1 row is explicitly rejected. Unseen rows have no
   distribution.
4. The batched run evaluates both draws for each context. Starting at 7,
   follow the resulting transitions recursively and sum the exact rational
   mass of all paths ending at 0. For conditioned greedy decoding, supply
   the initial color and always select the low draw afterwards. The
   comparison uses the entire sentence. A reachable cycle would prevent
   this finite enumeration; the test rejects a constructed cycle, even
   one with a possible exit. Such a cycle need not imply infinite output
   with probability one.
5. The [literal example](language.py#L247) also runs the complete process
   through the scalar simulator, one step at a time. For the stated
   vocabulary order, 72 training calls, one selection and four decoder
   calls give mask 1 and IDs `1,3,4,0`: `red lights flash` and end.
   All 77 calls together schedule 11,334 ticks and 549,846 copies.
   That run does not precompute a transition table or supply a response
   length.

**Independent arithmetic check.** Among IDs 1 through 6 there are three
odd and three even. A fixed low bit separates the colors in
`2 × 3 × 3 × 4! = 432` of 720 assignments. Two verb assignments give
864 exact fits. The lowest differing bit between the two colors is
the low, middle or high bit in respectively 864, 384 or 192 fits.
Without a distinguishing bit, each color gets half the right verb mass.
The mean probability of a sentence from the training language is therefore
`1/2` for the last word alone, `4/5` for the fixed bit and `1` for the
selected bit. Sampled length is three or four words with probability
`1/2` each, even for the inaccurate generators.

**Failure preserved.** In the separate gap panel, every candidate sees
the same `lights sometimes` ending before the verb. The selector picks
no bit in every fit. Each procedure gives 1,440 correct completions
among 2,880 color prompts and zero pairs with both right. Comparing
the same two prefixes proves the representation limit directly. The
two panels have different corpora; their aggregate difference alone
would not isolate a causal effect of adding one word.

## Real vocabulary, recorded inputs

The [score replay](scores.py#L95) checks the ZIP, member digests, row
shape and ledger order. The comparator builds a monotone key from finite
binary32 bits. For negative nonzero numbers it reverses the magnitude
order; both signs of zero compare equally. A balanced tournament of
16 rounds keeps the left entry on equality, preserving the lowest ID.
Only score bits and IDs enter the comparator. The host pairs adjacent
entries and transports the circuit outputs into the next round.

Across the 225 rows, 14,745,375 pair comparisons per precision produced
the same 225 winners as direct full scans. The archive marks 160 positions
reached with a naturally produced prefix; the other 65 supplied an
alternative history. These are token choices at selected positions,
not 225 end-to-end replies. Numeric comparison and transcript checks
include the [wrong destination](../bedrock/observed/binding.jsonl#L89).

Removing the 16 lowest fraction bits of each **final** score changed
zero winners and caused zero ties at the maximum here. Consequently
the refinement procedure inspected zero original scores in this sweep.
That result provides no test of the refinement branch on these inputs.
In a separate synthetic test, scores `0x3f800000` at ID 3 and
`0x3f800001` at ID 65535 collapse to a tie. Truncation chooses 3;
refinement restores 65535. No result here licenses reduced precision
inside the neural layers.

The same AI constructed and checked these experiments. Replaying two
Python versions, the archived simulator and alternative arithmetic checks
helps detect implementation errors. Independent replication remains open.
