# Reproducing the language experiments

From the repository root on macOS or Linux, with Python 3.9+:

```sh
L=research/cog-to-cogs/language
python3 -IBS -m unittest discover -s "$L" -v
```

The [tests](test_language.py) create a fresh copy with the required files
only, regenerate the recording, and compare both experiments and every
English output byte. They also test a damaged association, changed source,
empty recording, disabled assertions, competing lessons, cache reads,
role swaps, and preservation of individual control answers. No previous
`build/` files, model, phone, network or third-party packages are needed.

For a retained raw recording choose a **new** directory:

```sh
L=research/cog-to-cogs/language
OUT=build/cog-to-cogs/language-replay
python3 -IBS "$L/run.py" --portable "$OUT"
cmp "$OUT/results.json" "$L/results.json"
cmp "$OUT/english.jsonl" "$L/english.jsonl"
python3 -IBS "$L/order/probe.py" --portable "$OUT/cases.jsonl" > "$OUT/order.json"
cmp "$OUT/order.json" "$L/order/results.json"
```

Omit `--portable` to require one of the two registered Python binaries.
This flag exempts only the executable hash. The local comparison used
`-IBS` with assertions enabled and the executable check on. To replay
only the first comparison without storing cases, use
`python3 -IBS "$L/run.py" --portable --check`.

## Evidence

The [first lock](lock.json) covers 17 inputs: design and protocol, seven
study modules, three pre-existing switch modules and five prose files.
The [second lock](order/lock.json) adds its design, three new modules and
the first lock and results. The order experiment was designed in response
to the observed failures. The researcher who designed the learner also
constructed the controlled examples and checks. Two interpreter runs
and arithmetic checks do not establish independent replication.

| Item | SHA-256 |
|---|---|
| First input lock | `1075ed1d8f29dc96f15b119b4352149198f5df1abdb481739bad779d1f35bf72` |
| Original `cases.jsonl` | `bf1bd41cf11c7c6ffeec3b76c08c67f7b679eed25a0927a1d12493bad348a812` |
| [First export](results.json) | `a2d26156a6a50b438064d81999588d89742e0b9947794f0f6c7bd5d1df211d36` |
| [Free English attempts](english.jsonl) | `66ccfb261e2555287ace66b6d9e8381bd34a133903421cbee65e71d65867076d` |
| Second input lock | `ff8d187eee1ff4f753e8e9ea2b96c78506ebf8a4e336c9547f408343cf8621fd` |
| [Second export](order/results.json) | `76724853e666cfe5aaa6119f792d22162795e0e90765416c3791254ea43528e2` |

Local records are in `build/cog-to-cogs/language-1075ed1d/{py312,py39}/`.
The two 91,353,613-byte `cases.jsonl` files matched byte for byte.
Each has 45,091 lines:

* `fit` (211): name, input mode, sensor width, explicitly supplied
  separator if any, and ordered lessons (hex bytes and observed mask).
  Each subsequent attempt belongs to the current fit.
* `free` (33,960): fit name, probe, decoder, prompt in hex, sensor mask,
  exchanged memory if any, expected and emitted records in hex, status,
  cycle entry and ordered steps. Each step has an output ID, source and
  requested port/reply pairs. ID 0 is END, −1 missing, −2 conflict. A
  cycle is a repeated state before the next prediction.
* `effect` (10,200): condition, requested change, before and after worlds,
  target bit and success. The [recount](order/recount.py) parses outputs
  with an alternate listener, applies edits to lists of 100 individual
  lamps and checks every final state and 102 condition summaries.
* `forced` (720): fold, paragraph key, decoder, true bytes, and target,
  prediction and route at every step. A target of −1 is unseen. A missing
  prediction never earns credit for an unseen target. The recount obtains
  transition availability directly from the recorded training text.

The [follow-up](order/probe.py) records a further 30,240 attempts by
an ordered SHA-256 digest over individual inputs, both scoring keys,
statuses and outputs, plus 162,504 sequence checks. It reuses the first
study's 120-example vocabulary and associations in each of four settings.
`F` and `L` indicate first and latest suggestions, in `often`, `usually`
order. The `first` and `last` score columns refer to the main and
opposite keys. In the embedded-clause challenge the main key agrees
with the middle noun.

## What ran on the fabric

The [archived simulator](../../../archive/research/ca_routing/learn.py)
executes horizontal switch pairs with timed copies. In
[pulse.py](../generation/pulse.py), inputs `a, b, 1` yield `a AND b` and
`a XOR b` at two different times. A constant pulse supplies negation
through XOR. The fast evaluator packs parallel wires into integers.
Its results are checked against the literal simulator, including all
intermediate taps, on 103 input combinations for the first study and all
176 for the new [order cells](order/ordered.py). The 103 include exhaustive
small truth tables and selected wide arithmetic operands.

For one induced-separator fit each of the original gap, agreement and
primary command panels, the [gate driver](gates.py) also compared
4,441,393 scalar lane evaluations to literal results. It cached identical
inputs within each fit. These are component checks, not a site-by-site
run of a whole computer. The [arithmetic audit](audit.py) separately
rebuilt the separator and segmentation, unit IDs, successor counts,
saturated support registers, eligible and transferred links and all
358,976 decisions including sensor requests and cycle positions. Its
predictions do not feed the speaker.

* **External presentation and addressing.** The host loads records,
  removes spaces or permutes bytes for controls, indexes exact byte and
  byte-pair addresses, iterates occupied addresses, allocates exact string
  IDs in first-seen order, implements the sparse banks and copies, and
  provides valid/empty signals. It presents the same records in passes for
  segmentation, vocabulary and learning. There is no learned hash or
  implemented physical RAM controller. The database of example effects
  belongs to the listener and grader. No example lookup is available to
  the speaker at test time.
* **Learning.** The gate operations implement bounded increments,
  comparisons, separator choice, the weak-pair threshold, persistent
  presence, once/twice support, opposition and eligibility. The host
  enumerates occupied neighbor pairs for the separator product. Masks
  are transposed and routed by address. Compatible cues share at least
  one direct consequence and have no disagreement on any shared branch.
  Conflicting proposed transfers are suppressed. Transfer reaches one
  step. The 17-bit counters assert against overflow.
* **Decoding.** RAM hits and bus validity select the active sparse
  wires. The cells update history, scan and cache goal ports, combine
  votes, prioritize sources, detect simultaneous alternatives and
  choose an output address. The host schedules those operations,
  serializes the selected spelling, checks for a repeated complete
  deterministic state and executes only naturally completed commands.
  The additional order cells store the first and latest predictions,
  eliminate choices from observed successors and select the surviving
  prediction. No response length cap is used.
* **Scope.** This is an implementation of the specified functions with
  clocked gates and host-simulated sparse addressing. No claim of an
  independently operating physical device, self-designed learning rule,
  learned sensor factorization or general parser follows.

## Work and storage

Both comparisons used the same arm64 Mac. The first pair ran concurrently,
as did the second pair. Times include audits and recording. The initial
runner timed its measured body and the follow-up wrapper timed the child
process. Darwin `ru_maxrss` reports bytes. These are host measurements
for reproduction, unsuitable for comparing device speed or energy.

| Receipt | Elapsed ns | Peak resident bytes |
|---|---:|---:|
| [First, Python 3.12.15](py312.json) | 74,388,671,042 | 155,811,840 |
| [First, Python 3.9.6](py39.json) | 109,263,041,792 | 149,045,248 |
| [Order, Python 3.12.15](order/py312.json) | 4,880,060,791 | 219,283,456 |
| [Order, Python 3.9.6](order/py39.json) | 7,163,617,084 | 216,104,960 |

The first comparison called the packed circuits 16,053,352 times. Counts
include variable-width calls. The first export lists the sites, copy
wires and ticks of individual cells, gate calls by kind, and logical
register widths. For the induced separator:

| Training set | Units and history bits | Observed transitions including END | Distinct edges | Direct links | Transferred links |
|---|---:|---:|---:|---:|---:|
| Two gap phrases, original encoding | 7 | 9 | 9 | 0 | 0 |
| Agreement, first fit | 30 | 1,080 | 60 | 20 | 4 |
| Primary commands | 28 | 1,000 | 48 | 22 | 0 |
| English, within-file fit | 1,289 | 2,872 | 2,577 | 472 | 2,171 |

The primary commands add 44 bits for cached goal replies and validity.
The agreement follow-up adds 124 bits for two one-hot registers on each
of the two listening rows and two shared or four local rule bits. For
the within-file English fit the dense equivalent of support storage is
6,648,660 bits and the eligibility masks use 4,246,680 bits. These widths
exclude addressing, spellings, runtime overhead, training traces and
audit storage. They are neither physical memory readings nor minimum
implementations.
