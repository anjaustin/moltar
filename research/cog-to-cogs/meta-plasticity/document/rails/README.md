# Where generation broke

**The document reader kept replacing the generator's next choice after
the last real input.** Its rule had learned when a replacement predicted
the next observation. During generation the same rule could act on its
own earlier outputs. Disconnecting that rule at the start of an already
repeating state let **810 of 810** looping runs reach END.

The [separated reader](rails.cpp) gives generation the observed history
and one forecast. Every later choice belongs to the generator. Across
1,893 prompts per checkpoint this kept every observed prediction and
first choice, restored 1,816 natural endings per checkpoint and left the
same 77 missing answers. Both checkpoints still matched just one of
1,730 body continuations.

[Plan](PLAN.md) · [Measurements](results.json) · [Trace analysis](report.py) ·
[Python replay](replay.py) · [Generate](generate.py) · [Reproduce](#reproduce)

## RAW — hold the learned computation fixed

This is an inference intervention on the two trained [WikiText-2
document readers](../README.md). Their path tables and class votes
(`state.bin`, `pooled.bin`) already matched their respective controls
byte for byte. The persistent document counts and scores also stayed
frozen during generation. The state that changed was the **working list
of 16 distinct earlier inputs**, which shared one clock with generation.

The [original loop](../fabric.cpp#L325-L349) called `predict` on its
private history, called `remember(x)` on the input it had just used,
then appended its output as the next input. Consequently a generated
unit could be the current input on the next decision and a remembered
cue on the decision after that. Each cue could replace the path's
choice before emission.

There were 581 distinct prompts with a cycle: 195 only with both score
tables, 157 only with class scores, 229 with both readers. All other
prompts ended in both readers (1,235) or had a missing forecast in both
(77). Each missing forecast followed an unknown final prompt unit.

## NODES — separate the two connections

* **MEM** takes external observations. It stores each with the forecast
  made before it arrived, tracks earlier cues and commits the next
  forecast. The trained document table is read-only.
* **GEN** takes a private copy of the history and that single forecast.
  After emitting it, GEN advances only its private history. Its reader
  contains the original learned path and has no document records. The
  observer remains unchanged, including its pending forecast.

The split is a supplied wiring decision. The host supplies the sparse
storage, indexing, clocks and exact cycle detector. The path uses the
original compiled switches; document replacements use the original
`width`, `decide` and `choose` circuits. The diagnostic runs reconnect
the document readout to private copies. No fitting, token limit, repeat
penalty, cycle escape rule or text-specific exception was added.

### What happens when each connection changes?

| First forecast | Later document cues available to overrule GEN | Mode | Cycles, both scores | Cycles, class only |
|---|---|---|---:|---:|
| Path | None | `local` | 0 | 0 |
| MEM | None | **`split`** | **0** | **0** |
| Path | Moving list | `late` | 433 | 378 |
| MEM | Moving list, original behavior | `mixed` | 424 | 386 |
| MEM | Frozen prompt only | `snapshot` | 194 | 137 |
| MEM | Generated cues only | `echo` | 378 | 353 |

The boundary forecast alone caused no cycles here. Keeping only the
prompt in memory removed many loops, but the **current query** to that
frozen memory was still generated. This introduced 119 and 104 cycles
on prompts that previously avoided them. Generated cues alone also
sustained failures. The common connection was the authority to change
later emissions.

## REFLECT — replay the exact decisions

### A wrong turn before a natural ending

On validation row 4 the prompt ends `the European lobster`. Both paths
generated `) and Homarus americanus ( the American` and proposed
`lobster` next. At decision 8 the most recent cue was the generated
`the`, and the current input was `American`.

* That cue and input occurred together 687 times under the training
  rule. `Civil` followed 28 times, `lobster` once. A cue could be
  anywhere in the preceding 16 distinct inputs.
* The decisive votes were **shared class scores**. Class 149 recorded
  577–401 and 528–353 for replacement. It knows the cue's recency flag
  and the bit widths of 687 visits and one supporting observation. It
  has no field for whether a cue was observed or generated.
* The original choices produced `Civil War .` Suppressing just this
  replacement produced `lobster ) ,` in both readers. The separated
  path also produced `lobster ) ,`. Its later text shifts to another
  species, so this repair does not establish topic fidelity.

### Why the loops persisted

We replayed one full period of every repeated state. Each period
contained at least one step where the final answer differed from the
path on **that same history**. All 424 such steps in the first reader
and all 1,146 in the second used a generated cue for the final override.
The first divergence on the way into the loop sometimes involved a
prompt cue or the boundary forecast. Entry and persistence are distinct.

| Dominant repeated output | Prompts | Earlier cue | Current input | Path → replacement | Class votes, replace : retain |
|---|---:|---|---|---|---:|
| `, and the human` | 417 | `human` | `,` | `of` → `and` | 1,649 : 1,034 |
| `, and the state of Israel in the comical` | 380 | `and` | `,` | `inconsequential` → `and` | 462 : 397 |
| Same period | | `the` | `state` | `committed` → `of` | 528 : 353 |
| Same period | | `Israel` | `in` | `regards` → `the` | 3,699 : 2,227 |

For each changed phase, we took the path answer **once**, reconnected
the document reader, and followed the resulting branch. All 417 runs
in the four-unit loop returned to the same period. For the nine-unit
loop, suppressing any one of the three replacements led to END in all
1,140 branches. The [record](results.json) includes every smaller loop.

| Intervention | Both scores | Class only |
|---|---:|---:|
| Suppress the first divergence once, among original cycles: reached END | 303 / 424 | 316 / 386 |
| Same intervention, among original natural ends: entered a cycle | 278 / 1,392 | 239 / 1,430 |
| Suppress one changed phase, then reconnect: END / same period / other period | 2 / 417 / 5 | 1,142 / 0 / 4 |
| Disconnect at cycle entry for the rest of the branch: reached END | **424 / 424** | **386 / 386** |

### Why even completed responses shrank

Among naturally ending responses, 923 and 994 were shorter than their
paired path controls. No effective override selected END directly or
replaced END. In 453 and 566 of the shortened responses, the final
override chose a newline, after which the path chose END. In another
197 and 185 the final change selected a period. For example, `name`
followed by `.` triggered the same class 149 that displaced `lobster`.
It replaced `St` with a newline in 91 and 118 shortened responses.

On prompts scorable by both readers, the loss of distinct words relative
to the local control totaled 9,152 and 10,246 among completed responses,
and 4,969 and 2,853 among cycles. Counting cycles alone misses much of
the regression.

## SYNTHESIZE — what the split recovered

The original observed answers matched at **222,572 / 222,572** decisions
per checkpoint, including boundaries. Correct nonblank predictions
remain 37,621 and 38,492 of 213,886. The local and mixed free recordings
matched the originals byte for byte, including missing answers and exact
cycle entries.

| Reader | Correct first | END | Cycles | Mean distinct words | Mean prompt words reused | Immediate repeats |
|---|---:|---:|---:|---:|---:|---:|
| Real text | | | | 23.36 | 1.53 | 0.09% |
| Both, local | 382 | 1,816 | 0 | 21.93 | 1.00 | 0.03% |
| Both, mixed | 392 | 1,392 | 424 | 13.25 | 0.79 | 0.09% |
| Both, split | 392 | 1,816 | 0 | 21.90 | 0.99 | 0.03% |
| Class only, local | 401 | 1,816 | 0 | 22.19 | 1.03 | 0.02% |
| Class only, mixed | 406 | 1,430 | 386 | 14.08 | 0.85 | 0.10% |
| Class only, split | 406 | 1,816 | 0 | 22.01 | 1.02 | 0.03% |

The [original lexical measure](../topic.py) uses up to the first 30
known letter-containing words for scoring only. It omits cases with no
such prompt or response word. On the 1,630 and 1,621 prompts scorable
in both split and mixed runs, the split recovered 8.641 and 7.901
distinct words per response and 0.200 and 0.168 distinct prompt words.
It remained slightly below the original local controls on both means.

First-choice gains over local were 16 gains against six losses and 12
against seven. The earlier [gap diagnostic](../gap.py) compared numeric
IDs directly and counted five missing forecasts as matches to unknown
targets at unit one. The original free-response score used here always
required an emitted unit. Historical receipts are unchanged.

Both split readers stayed exactly on the reference through five units
in 7 of 1,737 eligible responses. Neither emitted a new adjacent pair
(0/142,064 and 0/137,468). The split isolates a cause of the regression
on this previously examined validation set. It leaves the problem of
generating a coherent new passage open.

## Reproduce

Use the [sealed parent run](../README.md#reproduce), its training tape,
the pinned WikiText environment and a fresh output folder. The official
test split remains reserved. No production setting or checkpoint changed.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
T="$B/wikitext2-consequences/tape"
D="$B/wikitext2-document"
W=research/cog-to-cogs/meta-plasticity/document/rails
R="$B/wikitext2-rails-reproduction"
"$P" -IB "$W/measure.py" "$T" "$D" "$R"
"$P" -IB "$W/replay.py" "$T" "$D" "$R" "$R/replay.json"
"$P" -IB "$W/report.py" "$B/wikitext2/dataset" "$T" "$D" "$R" "$R/results.json"
"$P" -IB "$W/generate.py" "$T" "$D" "$R" --arm document-class \
  --prompt ' Homarus gammarus , known as the European lobster'
```

The native simulator runs free branches before opening the forced
input. Each branch stops on END, missing or a repeated state keyed by
the complete readable suffix, cue list and boundary phase. A separate
Python replay recounted the queried pairs from all training rows,
read the saved path and class votes, and checked 22,716 responses
plus 5,546 intervention branches (1,587,141 decisions). It verified
every emitted unit, terminal condition, cycle entry and mixed
replacement. This is a check by the same investigator. Independent
external replication remains outstanding.

The standalone generator also reproduced the split results with all
1,893 prompts in reverse order for each checkpoint. The sanitizer build
matched the original 2,000-row training checkpoint's validation forecasts
and mixed responses. The local run is `build/cog-to-cogs/wikitext2-rails/`.
Its recording manifest has SHA-256
`5a008992282261e19f0955de9b75742b856474f7520283eec116a8770b0c0096`;
the [collected results](results.json) include the model and source hashes.
See the [parent](../README.md#reproduce) for the data revision and attribution.
