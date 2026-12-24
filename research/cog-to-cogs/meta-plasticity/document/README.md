# Can a carried document state keep the fabric on its subject?

**A carried state of the last 16 distinct document units raised nonblank
validation prediction, and almost all of the gain was on targets that had
already occurred earlier in the same document.** From blank, the
[earlier self-taught readout](../README.md) scored 36,351 of 213,886
nonblank units. With document challenges it scored **37,621**; with class
scores only it scored **38,492** against its control's 37,367. Both arms
still generated no unseen word pair, matched one of 1,730 body
continuations, and *re-used fewer prompt words than their controls*.
The prediction that the carried state would improve topical re-use was
falsified.

**Follow-up:** [Separating observation and generation](rails/README.md)
traced every repeating state. Keeping the observer's first forecast and
giving subsequent decisions to the generator cleared all 424 and 386
cycles on these prompts. The original failures below are preserved.

[Frozen design](PLAN.md) · [Fabric](fabric.cpp) · [Measurements](results.json)
· [Topic measure](topic.json) · [Generative gap](gap.json) · [Python rebuild](replay.json)
· [Reproduce](#reproduce)

## RAW

The [previous study](../README.md#what-a-bridge-would-have-to-cross)
measured what a bridge would have to cross:

* The fabric read about two units of history per decision. Real
  continuations re-used 1.53 distinct prompt words among their first 30
  words; the fabric re-used 1.00.
* Of 200,014 nonblank validation targets with a known predecessor,
  148,130 followed a transition observed in training. Every correct
  answer came from that group, so no reader that can only propose
  recorded outcomes could exceed 74.1%.
* On the training rows, 31.8% of word targets already occurred earlier
  in their document. Keeping the last 4 distinct units covered 2.1%;
  16 covered 12.8%; 64 covered 29.5%.

A word almost never equals the unit just read. The missing information
was in the document rather than the adjacent pair.

## NODES

The carried state is the 16 most recent distinct units of the current
document, most recent first. Each END starts a new document. In free
generation the generated units enter the state.

For the current input unit `x`, every kept unit `u` records the outcome
`y` under the pair `(u, x)`, keeping the most frequent outcome (earliest
breaking ties). After the address path answers `R`, kept units challenge
it most recent first:

1. A challenge exists only when pair `(u, x)` has a recorded outcome
   different from `R`.
2. The existing selection circuit chooses using class scores only. The
   class records whether `u` is the most recent kept unit, the bit width
   of the pair's visits and the bit width of its support for `R`. It
   contains no unit identities.
3. If the outcome equals `R` or the challenge, that side gains one
   class-score count.

| Supplied | Learned from blank |
|---|---|
| Carried state and its length of 16 | Every outcome recorded under a pair |
| Pair addressing, class, credit rule, margin of 2 | When a challenge is accepted, per class |
| Challenges follow the path of addresses | Everything the earlier fabric learned |

The earlier fabric's readout rule is unchanged. With challenges switched
off, every earlier arm reproduces its earlier saved state exactly.

## REFLECT

### Validation predictions

One pass on the previously examined validation split after every arm
was sealed. Nonblank targets total 213,886.

| Arm | What it has | Nonblank correct | Paired against | Changed | Gains | Losses | Net |
|---|---|---:|---|---:|---:|---:|---:|
| `learned` | earlier fabric, challenges off | 36,351 | | | | | |
| `document` | address and class scores, challenges on | **37,621** | `learned` | 23,203 | 1,970 | 700 | **+1,270** |
| `pooled-only` | earlier fabric, class only | 37,367 | | | | | |
| `document-class` | class scores only, challenges on | **38,492** | `pooled-only` | 22,134 | 1,905 | 780 | **+1,125** |
| `document-prefix` | 2,000-row rebuild arm | 26,068 | | | | | |
| `blank` | every score zero | 34,290 | | | | | |

Both document arms beat their controls, so **prediction 6 held**. The
best result, 38,492, remains 1,039 below the earlier nine-switch
learner's 39,531. The new source supplied 24,556 of 222,572 validation
decisions for `document` and 23,505 for `document-class`.

### Where the gain came from

On the 77,577 nonblank targets that had already occurred earlier in
their validation document:

| Comparison | Group | Changed | Gains | Losses | Net |
|---|---|---:|---:|---:|---:|
| `document` versus `learned` | earlier in document | 6,535 | 1,451 | 259 | **+1,192** |
| | not earlier | 16,668 | 519 | 441 | +78 |
| `document-class` versus `pooled-only` | earlier in document | 6,301 | 1,435 | 296 | **+1,139** |
| | not earlier | 15,833 | 470 | 484 | −14 |

Almost the whole gain is on targets already present in the document.
The class-only arm slightly lost on targets not seen earlier. Prediction
7 held.

### Topic measure, fixed before scoring

For each eight-unit prompt, count distinct prompt words that reappear
among the first 30 words of a continuation. Repeating one word cannot
raise the count. The real continuation gives the reference; two guards
are distinct words and immediate repeats.

| Continuation | Mean distinct words | Mean prompt words re-used | Re-using at least one | Immediate repeats |
|---|---:|---:|---:|---:|
| Real continuation | 23.36 | 1.53 | 78.4% | 0.1% |
| `learned` | 21.93 | 1.00 | 65.3% | 0.0% |
| `document` | 13.25 | 0.79 | 57.7% | 0.1% |
| `pooled-only` | 22.19 | 1.03 | 66.7% | 0.0% |
| `document-class` | 14.08 | 0.85 | 59.6% | 0.1% |

Both document arms re-used fewer prompt words and had fewer distinct
words than their controls, so **prediction 8 was falsified**. On the
common prompts, `document` re-used more words than `learned` in 256
cases, tied in 874 and fewer in 499; its mean distinct-word count was
8.669 lower. `document-class` re-used more than `pooled-only` in 271,
tied in 873 and fewer in 477; its distinct-word count was 8.081 lower.
Immediate repeats stayed near zero; the degeneration was longer loops
and shorter vocabulary, not local stutter.

### Free generation and the gap

| Arm | Natural ends | Cycles | Missing | Emitted units | Exact body continuation | Unseen generated pairs |
|---|---:|---:|---:|---:|---:|---:|
| `learned` | 1,816 | 0 | 77 | 141,537 | 1 / 1,730 | 0 / 141,537 |
| `document` | 1,392 | 424 | 77 | 79,387 | 1 / 1,730 | 0 / 79,387 |
| `pooled-only` | 1,816 | 0 | 77 | 139,216 | 1 / 1,730 | 0 / 139,216 |
| `document-class` | 1,430 | 386 | 77 | 75,915 | 1 / 1,730 | 0 / 75,915 |

The largest loop was `, and the human` in 417 `document` responses and
`, and the state of Israel in the comical` in 380 `document-class`
responses. The carried state created longer cycles and ended fewer
responses naturally. It still proposed only outcomes recorded in
training, so no generated adjacent pair was unseen.

| Given true text, units 1–5 | Unit 1 | Unit 2 | Unit 3 | Unit 4 | Unit 5 |
|---|---:|---:|---:|---:|---:|
| `learned` correct | 387 | 415 | 389 | 346 | 325 |
| `document` correct | 397 | 435 | 400 | 351 | 338 |
| `document-class` correct | 411 | 437 | 417 | 358 | 343 |
| `learned` free survival | 382 | 132 | 58 | 12 | 9 |
| `document` free survival | 392 | 132 | 55 | 8 | 5 |
| `document-class` free survival | 406 | 130 | 46 | 8 | 5 |

The denominator at unit 1 is 1,893 prompts; at unit 5 it is 1,737.
`document` read more of its own generated history than `learned`
(2.08, 2.80, 3.24, 3.43, 3.51 units at units 1–5 versus 2.08, 2.79,
3.17, 3.23, 3.26), and after its first mismatch equalled the true unit
on 1,539 of 60,574 opportunities versus 1,255 of 92,996. But it emitted
fewer units in total, and still no unseen pair. On the true validation
tape, 51,954 of 202,463 adjacent pairs (25.7%) never appeared in
training.

### Predictions

| # | Prediction | Result |
|---|---|---|
| 6 | Each document arm beats its control on nonblank validation. | **Held.** +1,270 and +1,125. |
| 7 | Part of the gain is on targets that occurred earlier in the document. | **Held.** Earlier group gains 1,451 and 1,435; net +1,192 and +1,139. |
| 8 | Each document arm re-uses more distinct prompt words than its control, with no fewer distinct words. | **Falsified.** Both re-used fewer and had fewer distinct words. |
| 9 | The earlier arms are unchanged by the new code. | **Held.** All seven matched byte for byte in saved state. |

### Checks

* Every arm was sealed before the first validation pass. The seven
  earlier arms rebuilt with challenges off matched the earlier sealed
  `state.bin`, `pooled.bin` and `answers.bin` byte for byte. Re-running
  `learned`, `pooled-only` and `blank` on validation reproduced their
  earlier recordings exactly, and `blank` repeated the frequency reader
  on 222,572 of 222,572 decisions.
* A separate Python rebuild reconstructed every committed training answer
  of `document-prefix` (121,595 events), all 853,402 pair records, all
  1,472,664 pair-outcome records, the document class scores, and the path
  address and credit records. It uses plain comparisons and final saved
  indexes, not the native trainer's rearrangement.
* Independent external replication remains outstanding. This is a host
  simulation: sparse storage, indexing, scheduling and cycle detection
  are supplied by the host. The official test split stays reserved.

### Cost

The full `document` arm trained in 42.34 seconds with peak resident size
3.11 GB; `document-class` took 30.46 seconds and 2.94 GB. Each saved
571.2 MB document file in addition to the earlier 248.8 MB state and
class scores. The document table held 9,499,033 distinct pairs after
training, compared with no document file for the earlier arms.

### Changes to scripts before the recorded pass

No fabric code, carried length, class, margin, credit rule, arm or
scoring criterion changed after the design was frozen or after the
recorded validation pass. Three script errors were corrected before the
recorded validation pass: the document build pointed at the wrong
plasticity directory, the evaluator loaded the earlier seal verifier
instead of the document one, and the evaluator needed separate paths
for the earlier meta and plasticity recording directories and the
pinned PyArrow environment. The failed attempts did not produce a
reported score and their fresh output directories were removed before
the recorded run.

## Reproduce

Use the pinned WikiText environment and the original training tape.
Build the earlier meta study first or point at its sealed run. All paths
below start at the repository root; use fresh output directories.

```sh
B=build/cog-to-cogs
W=research/cog-to-cogs/meta-plasticity/document
P="$B/wikitext2/env/bin/python"
T="$B/wikitext2-consequences/tape"
R="$B/wikitext2-document-reproduction"
"$P" -IB "$W/build.py" "$T" "$R/run" "$B/wikitext2-meta/run"
"$P" -IB "$W/evaluate.py" "$B/wikitext2/dataset" "$T" "$R/run" \
  "$B/wikitext2-meta/eval" "$B/wikitext2-plastic/eval" "$R/eval"
"$P" -IB "$W/replay.py" "$T" "$R/run" "$R/replay.json"
"$P" -IB "$W/topic.py" "$T" "$R/eval" "$R/topic.json"
"$P" -IB "$W/gap.py" "$R/run" "$R/eval" "$R/gap.json"
"$P" -IB "$W/collect.py" "$T" "$R/run" "$R/eval" "$R/replay.json" \
  "$R/topic.json" "$R/gap.json" "$R/results.json"
```

The first command compiles the earlier circuits, trains ten arms from
blank and seals them; the optional earlier run path turns on the
byte-for-byte earlier-arm check. The second scores validation once and
checks the earlier arms' recordings and the zero-score frequency reader.
The third independently rebuilds the `document-prefix` arm. The next two
compute the fixed topic measure and the generative gap. The last verifies
all receipts and writes one collected record.

The local record is `build/cog-to-cogs/wikitext2-document/`. Its sealed
training file has SHA-256
`0fbd5d688536278ce3abdafdf1a4d85ebbd0741f52f243414fc24fead928a3c4`;
its validation file
`982273f2b0b213d413db9939cf1024ff54a3ea855c4b3950d8db5a28128cca56`;
the replay receipt
`eee2e14e95831cba0023b17fc34989eeaf4a03d299d1aa5a376c10465d71373f`;
the topic receipt
`c1981e48d1c0b7092b1bb4eaba8d883e1ef0b744492c86e6063468fa2692d293`;
the gap receipt
`cf5ed271ce45efcfc67590fe3b622cd5abbd5e74219e89e2c1cdebfe765ae2ca`;
and the collected results
`f537e2c51ab71e70c9a4f7ee2539115c6a246fd41a584095e40e1a70111dad89`.

Data: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
`wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
WikiText by Merity, Xiong, Bradbury and Socher; Wikipedia contributors,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL.
