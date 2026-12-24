# Does controlling future writes help on WikiText-2?

**Yes for next-unit prediction on validation.** The controller added 500
correct decisions to the new learner. Most of the improvement over the old
checkpoint was already present with the controller disabled. Both new
models usually reached END, yet neither reproduced a single body continuation.

[Plan before training](PLAN.md) · [Measurements and hashes](results.json) ·
[Switch compiler](switches.py) · [Sparse simulator](fabric.cpp) ·
[Replay](replay.py) · [Reproduction](#reproduce)

## RAW — every nonblank validation unit

| Learner | Correct / 213,886 | Accuracy | Missing | Conflicts |
|---|---:|---:|---:|---:|
| Original Speaker + Order | 31,293 | 14.63% | 7,167 | 14,795 |
| Original frequency | 34,290 | 16.03% | 7,167 | 0 |
| New, always writable | 39,031 | 18.25% | 61 | 0 |
| **New, controlled writes** | **39,531** | **18.48%** | **61** | **0** |

The controlled learner gained 11,567 and lost 3,329 correct predictions
against Order. Against the always-writable run, 18,965 decisions changed:
2,298 gains, 1,798 losses and 14,869 changes between misses. The net gain
was 0.234 percentage points. On letter-containing targets in body rows
absent from training, the scores were 22,580 (Order), 24,360 (frequency),
27,403 (always writable) and 27,898 (controlled) out of 175,349.

These are exact counts on the previously used validation split. Both
checkpoints were sealed before scoring. Test remains reserved.

## NODES — what acquired a new function?

The two banks use the same learning rule. One receives successive observed
units. The other receives the forecasts committed just before each of those
units arrived. Both predict the next external observation. A forecast can
address the second bank, but cannot supply a training target.

* **Discovery.** Start with the latest input. Its most frequent successor
  leads; the earliest occurrence breaks ties. A different outcome opens
  one more line to the preceding input. The circuit can keep following
  disagreements back to the row boundary. Earlier occurrences supply counts
  to the newly distinguished addresses. Only forecasts actually made at
  the time get feedback. The longest allocated histories were 87 inputs
  for observations and 44 for forecasts (30 with control disabled).
* **Choice.** At each more specific address, a [nine-site board](../write-control/README.md)
  selects the inherited answer or that address's candidate. A final board
  keyed by the latest observation and preceding forecast selects between
  the banks. An available answer passes through if the other is missing.
* **Learning.** When exactly one of two present candidates wins, the
  connected circuit reads the board, applies `D`, and reads it again.
  If it changed a correct choice it undoes the change and protects that
  choice. A protected loss opens the board for the next contest while
  retaining the current choice. An open loss changes the choice immediately.
  Both-wrong events update the evidence without awarding either route a win.
* **Control.** Silencing just the controller launch leaves `D` and undo
  available. Each learner feeds back its own forecasts. The raw observation
  support files matched byte for byte. The forecast histories and their
  learned addresses diverged.

The compiler simulates the connected 253-tick transaction (22 sites,
112 timed copies when enabled) on every reachable board and winner input.
It caches the full resulting orientations. The other circuits compile
from the existing AND and XOR switch pairs. C++ supplies sparse memory
indexing, storage, execution order, record replay and cycle detection.
This is a host simulation. The wiring, comparison rule, available history
inputs, addressing scheme and initial preference are supplied. The fabric
learns when the board becomes protected or writable at each address.
It has no mechanism here to invent the controller itself.

### First different training prediction

At this address both the incoming unit and its forecast were `Chronicles`.
The [recording](results.json) lists all visits through the first difference.
Rows are one-based; positions count earlier units including empty ones.

| Train row:position | Observation bank | Forecast bank | Actual | Controlled / always writable |
|---|---|---|---|---|
| 4:28 | III | `:` | III | III / III |
| 5:20 and 5:67 | III | `:` | II | III / III |
| 6:58 | III | II | II | III / III |
| 6:62 | II | II | III | II / II |
| 10:10 | III | II | III | **III / II** |

The first success protected the observation route. Neither candidate
won on row 5. The loss at 6:58 reopened the protected board. The other
board immediately changed sides. At 6:62 both candidates agreed, hiding
the difference. At 10:10 it affected the output. Across the corpus the
controller closed a board 320,699 times and reopened one 62,878 times.
The two runs made 176,553 different training predictions.

## REFLECT — where the gain came from

The observation bank's own proposal was correct 39,140 times. The forecast
bank supplied 704 correct answers at the 7,167 positions where the
observation bank was silent. When an observation proposal existed, the
forecast bank displaced it 9,419 times, gaining 917 and losing 1,230.
Of the gains, 27 supplied a successor never observed after that known
unit in training. The overall gain from the final selection was 391.
These are simultaneous proposals in one trajectory. Removing a bank
throughout training could also change the later histories.

With control disabled, overrides gained 1,056 and lost 1,887. Of the 500
net hits separating the trained runs, 343 came at positions where both
runs offered the same pair of proposals; the other 157 came when proposals
differed. This comparison includes the downstream effects of earlier writes.

### What happened when the true prefix stopped

Every row with more than eight words supplied the original eight-word
prompt. No length cap or forced stop was used. A cycle requires an exact
repeat of the suffix of input pairs covering every reachable read address.
Generated symbols advance a private read history; no learned state changes.

| Outcome / 1,893 prompts | Order | Always writable | Controlled |
|---|---:|---:|---:|
| Natural END | 340 | 1,892 | 1,890 |
| Cycle | 1,463 | 1 | 3 |
| Missing / conflict | 77 / 13 | 0 / 0 | 0 / 0 |
| Correct first emitted unit | 373 | 426 | 431 |
| Exact continuation and END | 0 | 67 | 41 |
| Exact body continuation / 1,730 | 0 | 0 | 0 |

Every new exact continuation contained only heading delimiters and
whitespace. Among 1,764 references containing a letter or digit, both
learners matched zero. The controlled run ended without adding any
letter or digit on 203 prompts. Its three cycles were rows 1,662, 3,647
and 3,748. The controller produced two fewer natural ends and 26 fewer
exact heading completions than the always-writable run.

## SYNTHESIZE — how 1,065 responses reached the same ending

No training row ended with `was a member of the genus .` followed by
newline. Yet 1,065 controlled responses did. [Tracing the final eight
units](collect.py) found the same route at each step across all 1,065:

| Winning input history | Output | Training support / visits |
|---|---|---:|
| `he` | `was` | 911 / 5,947 |
| `he was` | `a` | 46 / 911 |
| `he was a` | `member` | 3 / 46 |
| `member` | `of` | 196 / 278 |
| `of` | `the` | 16,949 / 56,889 |
| `member of the` | `genus` | 5 / 142 |
| `the genus` | `.` | 9 / 78 |
| `.` | newline | 14,243 / 73,388 |

All eight choices came from the bank trained on observations. During
generation it reads its own emitted text after the prompt. The route
that selected `genus` used only `member of the`; the earlier `he` had
no say in that choice. Local predictions can assemble a common ending
without retaining the subject that made a continuation appropriate.
The result establishes a change in next-unit prediction and termination.
Coherent generation remains unresolved.

## Reproduce

From the repository root, use the [pinned WikiText environment and
data](../wikitext/README.md) with Python 3.12, PyArrow 20 and `clang++`
with C++17. The [original audit](../wikitext/redteam/README.md#reproduction)
provides the hash-checked `decisions/alternatives.jsonl` and
`generation/free.jsonl` for paired scoring. Training has no dependency
on the original model or audit. Use fresh output directories.

```sh
W=research/cog-to-cogs/plasticity
B=build/cog-to-cogs
D="$B/wikitext2/dataset"
P="$B/wikitext2/env/bin/python"
R="$B/wikitext2-plastic-reproduction"
"$P" -IB "$W/stream.py" "$D" "$R/tape"
"$P" -IB "$W/train.py" "$R/tape" "$R/run"
"$P" -IB "$W/evaluate.py" "$D" "$R/tape" "$R/run" "$B/wikitext2-red" "$R/eval"
"$P" -IB "$W/replay.py" "$D" "$R" "$R/replay.json"
"$P" -IB "$W/collect.py" "$R" "$B/wikitext2-red" "$R/verified"
```

Use the existing trained state on this Mac:

```sh
python3.12 -IBS research/cog-to-cogs/plasticity/generate.py \
    build/cog-to-cogs/wikitext2-plastic --prompt " Homarus gammarus , known as the European lobster"
```

The native checkpoint uses little-endian words. `model.bin` is the frozen
reader, `observed.bin` and `prior.bin` are counts and occurrence links,
and `commitments.bin` records each decision made before consuming the
next target. `eval/` contains every forced decision and free response.
The original verified archive `build/cog-to-cogs/wikitext2-plastic/verified/wikitext2-plasticity.zip`
has 50 entries and SHA-256 `2f068864db139bccbd69b3fbc346936740b5f8b34cb65532680785eb78a3fda5`.

Training consumed 36,718 rows, 10,914,845 UTF-8 bytes and 2,136,211
events including END. Shared preparation took 12.965046583 seconds.
The controlled process took 21.985523125 seconds including saving
state, with a measured peak resident size of 1,483,685,888 bytes.
Its reader plus vocabulary occupied 160,670,524 bytes. The always-writable
process took 21.517325125 seconds. Times exclude compilation and validation.

The separate Python replay counted every suffix from its first occurrence,
hiding a child until its parent had diverged. It matched all training
forecasts, evidence counts, board orientations, validation decisions and
responses in both runs. This is a same-investigator check. External
replication remains outstanding.

Data: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
`wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
WikiText by Merity, Xiong, Bradbury and Socher; Wikipedia contributors,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL.
