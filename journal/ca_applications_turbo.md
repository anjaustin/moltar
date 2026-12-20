# Application trials, failures and reproduction

**20 December 2026 · [Results](ca_applications_synth.md) · [Derivations](ca_applications_reflect.md) · [Code](../research/ca_applications/)**

All new executions were offline on the host. The one hardware analysis rereads an existing capture. The original experiments at [`1aec399`](https://github.com/anjaustin/moltar/commit/1aec399ea7ac83e155ff7a976fb57caf0716939b) are unchanged. Numbers below count logical events, switch transitions, bytes or test cases. They do not measure handset speed or energy.

## Reproduce from the repository root

Python 3.9.6, standard library, and Lean 4.23.0. No phone, vendor files, network access or credentials are needed to run the code. The optional image experiment takes a public dataset as a local input.

```sh
python3 -B -S -m unittest discover -s research/ca_applications -v
python3 -B -S research/ca_applications/events.py
python3 -B -S research/ca_applications/fixture.py
python3 -B -S research/ca_applications/activity.py
python3 -B -S research/ca_applications/inspection.py
python3 -B -S research/ca_applications/music.py
python3 -B -S research/ca_applications/imaging.py --exhaustive
python3 -B -I -S research/ca_applications/check_lean.py
```

For the real masks, download the [UCI archive](https://archive.ics.uci.edu/static/public/178/semeion+handwritten+digit.zip) as `semeion.zip` and add `--semeion semeion.zip` to `imaging.py`. The script reads only the pinned `semeion.data` member in memory. To render the [recording](../research/ca_applications/one_tick.wav), add `--wav replay.wav` to `music.py`, using a fresh path. The proof checker accepts `--lean /path/to/lean`.

The seven [regression tests](../research/ca_applications/test_applications.py) passed. Ruff passed on the new directory. The [proof checker](../research/ca_applications/check_lean.py) checked 12 named theorems and their axiom lists and rejected seven deliberate changes. The changes misroute a tie, alter strictness, erase a row tag, duplicate a pixel, omit the decoder's previous bit, change the overflow bound and remove one child's input cost. The proofs cover the column recurrence, ranking, tagging, image reconstruction, row arithmetic and the abstract OR tree. The time-to-edge and placement arguments are [written proofs](ca_applications_reflect.md). The enumeration results are executable finite checks.

## 1. Can one launch represent a vote, an address or a timestamp?

[Simulator](../research/ca_applications/events.py) · [Column argument](ca_applications_reflect.md#1-a-column-selects-one-event)

**Test.** Launch a sample on each occupied row with the same phase for equal values. Try to read the median of five. Inputs `7,2,7,4,2` produce `2,4,7`. The third port says 7; the correct median is 4. The two missing votes merged. Among all `4⁵=1,024` complete inputs over `0…3`, this interpretation gave 200 correct medians, 640 wrong ones and 184 missing third outputs.

**Refinement.** Use equal labels for set membership. For separate votes give each row a unique phase within a value. The same five samples now arrive on the observation row at ticks `17,21,31,44,47`. Subtract the path offsets to get `11,14,23,35,37`. Dividing by five gives `2,2,4,7,7` with source rows `1,4,3,0,2`. The two schedules allocated 20 and 50 ticks including drain. Timing resolution is a real cost.

* With five inputs chosen from absent or `0…3` and widths 1, 3 and 5, each encoding passed 9,375 tests against ordinary sorting with or without a set. At full width the untagged design removed 4,096 duplicate arrivals across the test set. Tagged inputs had no mergers.
* All 4,096 twelve-bit snapshots yielded the exact ordered lists, 24,576 addresses in total. An independent bit scan served as the reference. A one-tick delay can make row 1 look exactly like row 0: launch times `(absent,1)` and `(0,absent)` have identical exit observations. This excludes unsynchronized source identification.
* Reuse failed without restoration. For two rows `(0,absent)` first arrived at `(rank,tick)=(0,3)` and next at `(1,4)` when the switches were retained. In the [balanced version](ca_applications_reflect.md#2-a-reusable-voting-rectangle), all 4,096 snapshots ran in a single sequence with restored switches. The same frames also computed the eleven-of-twelve predicate.
* Every threshold `1…n` on every input for `n=1…10` passed: 18,434 cases. Balanced checks reject a missing visit, third visit, merger or changed final bit. All 64 ordered pairs of three-input majority frames passed. Disabling switching caused 4/8, 16/32 and 64/128 wrong majority decisions for 3, 5 and 7 inputs respectively.

| All rows hit at tick zero | Sites, including launch and readout | Last arrival | Scheduled ticks | Visits |
|---:|---:|---:|---:|---:|
| 1 | 4 | 2 | 3 | 3 |
| 8 | 81 | 16 | 17 | 80 |
| 80 | 6,561 | 160 | 161 | 6,560 |

One full-width snapshot uses `(n+1)²` sites. A conventional scan or priority encoder needs no launch rail or time decoder. See [GPU Gems 3, §39.3.1, stream compaction](https://developer.nvidia.com/gpugems/GPUGems3/gpugems3_ch39.html) for an established parallel approach and [NIST's description of race logic](https://www.nist.gov/news-events/news/2021/05/race-logic-novel-circuitry-solves-myriad-computationally-intensive-problems) for prior work on encoding information in time. Neither establishes a performance result for this grid.

## 2. Can a fixture reject bad calibration?

[Fixture](../research/ca_applications/fixture.py) · [Protocol](ca_applications_reflect.md#3-which-decisions-should-become-permanent)

**Test.** The three test patterns `AA,CC,F0` identify a pin. They also accept a stuck-low output as pin 0 and a stuck-high output as pin 7. Adding `69` rejected both. Each pattern uses a triplet of readings. Two `3×4` voting rectangles copy their taps to the existing 68-switch learner. The known source never enters the simulation. The resulting 92 switches use 100 ticks and 468 scheduled copies for three patterns, 133 ticks and 624 copies for four. The raw driver supplies complementary rails and a fixed clock.

**Verification.** All 4,096 possible twelve-bit histories ran through the four-pattern circuit. The drained state depended only on the four majorities: 16 distinct states. Across training there were 30,720 record writes and zero reactivations over 2,451,456 subsequent record bit-ticks. After each distinct final state the test asked every byte and its complement. The 2,048 valid pairs of answers determined a value; 2,048 pairs rejected all candidates. The 15 shorter majority transcripts produced 2,626 decisions and 1,214 deferrals. Removing the record path from the pin-5 example left eight candidates: two unanimous answers and 254 deferrals. Direct enumeration of matching pins checked every answer.

The next table reuses those histories for every possible hidden pin. The counts are exhaustive weights, **not frequencies in real equipment**. Each majority word has `4⁴` raw realizations.

| Incorrect majorities | Pin × raw history combinations | Result |
|---:|---:|---|
| 0 | 2,048 | Identified correctly |
| 1 | 8,192 | Rejected |
| 2 | 12,288 | Wrong pin accepted |
| 3 | 8,192 | Rejected |
| 4 | 2,048 | Wrong pin accepted |

**Counterexample.** For pin 0 the correct majorities are `0001`. Two wrong groups can produce `1101`, a valid pin-3 response. Repetition alone gives no protection against shared causes. In a real example of correlated sensor failure, [ATSB AO-2018-053](https://atsb.gov.au/investigations/ao-2018-053) records that covers were left on all three airspeed probes of one aircraft. The analogy concerns only the assumption of independent failures. This experiment is a simulated single-wire fixture, with no safety qualification.

**Intervene after training.** For a learned pin 5, flip pin 1's exclusion record externally between training and inference: no answer changes. The record had already acted when written. Suppress pin 5 in the working copy instead: all 256 queries reject. Reactivate just pin 1: 128 defer. Swap both working bits: all queries produce a definite answer and 128 are wrong. [Fault tests](../research/ca_applications/test_applications.py) distinguish an intact history from a dependable live readout. The injected flips are deliberate violations of the normal transition rule.

A conventional decoder uses three majority bits for the index and one odd-parity check to reject bad words. It matches this terminal decision with much less machinery. The cellular fixture exposes the evolving set of possibilities and the exact visits responsible for each exclusion. A conventional bit mask can represent that set too.

## 3. Does the amount of work fall?

[Activity test](../research/ca_applications/activity.py) · [Tree cost](ca_applications_reflect.md#7-does-learning-reduce-subsequent-activity)

Hold the query program fixed, change only the state left by training, and issue `x, complement(x)` for every byte in increasing order. A site counts as active if it changes at least once during those 512 presentations. Every visit toggles a switch. Check each returned pair against all remaining pins. All prefixes with the same number of survivors agreed on the counts below for the order `AA, CC, F0, 69`.

| Pins remaining | General reader: sites / flips | Direct reader: sites / flips | OR tree alone: sites / flips |
|---:|---:|---:|---:|
| 8 | 53 / 36,670 | 37 / 18,238 | 21 / 12,094 |
| 4 | 49 / 32,480 | 33 / 14,048 | 17 / 7,904 |
| 2 | 43 / 29,056 | 27 / 10,624 | 11 / 4,480 |
| 1 | 38 / 26,880 | 22 / 8,448 | 6 / 2,304 |
| 0 (invalid) | 32 / 24,576 | 16 / 6,144 | 0 / 0 |

The last row is a failed calibration. The general reader uses 10,752 ticks, 12,288 launches and 22,528 scheduled copies at every stage. Specializing the reader once for pin selection gives 5,632 ticks, 4,096 launches and 14,336 scheduled copies at every stage. In that reader the number of copies actually carrying a 1 fell from 9,088 to 1,536 between eight survivors and one. No processor time, transistor activity or joules were inferred from these counts.

**Attack the explanation.** If the number of candidates alone determined activity, the order of equally informative tests would make no difference. The same direct reader was used for every order, every possible partial answer and every query pair. Both columns measure **tree flips per complete query sweep**, independently after each prefix.

| Test order | Four pins left | Two pins left |
|---|---:|---:|
| `AA CC F0` | 7,904 | 4,480 |
| `AA F0 CC` | 7,904 | 4,096 |
| `CC AA F0` | 7,136 | 4,480 |
| `CC F0 AA` | 7,136 | 3,712 |
| `F0 AA CC` | 6,272 | 4,096 |
| `F0 CC AA` | 6,272 | 3,712 |

As a separate intervention, directly initialize the exclusion records and working switches for **every one of 256 subsets**, including subsets the chosen training sequence cannot reach. The independent cost formula predicted the measured tree flips for each. Over every single-pin removal and byte with its complement, all 262,144 comparisons removed between 2 and 9 tree flips each. Among all subsets of size four and size two, `F0 CC AA` attained both minima and `AA CC F0` both maxima. After identification the costs coincide. The order matters when queries occur between lessons.

## 4. A two-tick application on real masks

[Image and contact replay](../research/ca_applications/imaging.py) · [Channel equations](ca_applications_reflect.md#4-two-ticks-on-a-mask)

**Old physical evidence.** In the pinned [first two-tick frame](../research/ca_routing/paired/pair-00.xz), 5,497 sites with west and south neighbors had all three input codes in `{0,4}` after unpacking. For center/west/south combinations `000…111` in binary order, counts were `5304,54,57,8,55,9,9,1`. Channels 2, 3 and 4 satisfied the image equations at all of them. The [archived coefficient intervention](../research/ca_routing/paired/disable-east.xz) removed all ten adjacent-pair signals in this subset while preserving channels 3 and 4. The [repeat](../research/ca_routing/paired/repeat.xz) recovered the entire original payload. Those inputs were the original cellular experiment. **No handwritten image was submitted to the phone.**

**New CPU work.** The unchanged [two-tick arithmetic](../research/ca_routing/paired.py) used the original coefficient patch, SHA-256 `75c34439308bf91fd4d093dbd0bef8a9a0068103a52450def5d8b39761503c36`. For each field the scalar model produced the synthetic pyramid and feature maps. A second implementation checked all 172,800 bytes of the final map against pulse scatter. The digest below covers concatenated full predicted payloads in processing order. Input layout: 120 columns, five groups of 16 pixels plus one zero guard per column. Images can straddle fields; each vertical column stays intact.

| Input | Modeled frames | Full predicted bytes | SHA-256 |
|---|---:|---:|---|
| 16 contacts, `A42D` | 17 | 29,192,400 | `2bc6409cdeb4285eed6213e88899ef5e3f2ac0f98c4afcae904776e9ba693f81` |
| 80 contacts, all active | 81 | 139,093,200 | `b3db60f2c7f3133270876a0d557a096258cc7a4f1e5ff0ed64f8d5352816a064` |
| All 65,536 sixteen-bit columns | 110 | 188,892,000 | `9929594d30770cf06d478e6645479c6adcb81270957a54a1e492827f39d14af0` |
| Semeion masks | 43 | 73,839,600 | `d0722a8b4a33f1506c916457a1c14361540f504d9c41533860acb72137876fc8` |

The contact runs start on the north and east edges of an otherwise empty plane. Only measured-format output bits feed the next simulated frame. The first recovered addresses `15,13,10,5,3,2,0`; the second recovered `79…0`. Both reproduced every expected exit and the drained field. An 81-frame chain is a poor fit for a task a CPU can solve by scanning an 80-bit mask.

**Real data.** [Semeion Handwritten Digit](https://doi.org/10.24432/C5SC8V) (1998), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset description](https://archive.ics.uci.edu/dataset/178/semeion+handwritten+digit). Input member SHA-256 `f43228ae3da5ea6a3c95069d53450b86166770e3b719dcc333182128fe08d4b1`. Use the 256 binary pixel fields in file order, reshaped as 16 rows. Ignore the ten label fields. This tests mask processing, with no digit classification.

All 1,593 masks reconstructed exactly, 407,808 pixels including 134,016 foreground pixels. There were 92,203 transitions within the masks and 6,823 guard closures: 49,513 vertical runs. Omitting the guard loses explicit end markers at the top. Cumulative XOR can still recover a known-length column without the guard.

**Compression failed.** Compare whole streams, packed row-major, first bit high. Run storage uses four bits per column for its count and one byte per run (four bits each for start and inclusive end). It beat 32 bytes on 238 images, tied on 37 and lost on 1,318. An independent integer XOR of neighboring rows and a regular-expression count of runs reproduced the totals.

| Representation | Bytes | After zlib 1.2.12, level 9 |
|---|---:|---:|
| Original bitmap | 50,976 | 28,108 |
| Transition bitmap, no guard | 50,976 | 34,240 |
| Column counts and runs | 62,257 | 39,938 |

Differencing rows before coding is an established idea; compare [PNG's Up filter](https://png-mng.sourceforge.net/pub/png/spec/1.2/PNG-Filters.html), which subtracts bytes modulo 256. The cellular transform uses per-pixel XOR. The demonstrated use is finding runs or transitions. The encoding and storage test runs on the host.

## 5. An instrument and a maintenance test

[Instrument](../research/ca_applications/music.py) · [Listen](../research/ca_applications/one_tick.wav) · [State inspection](../research/ca_applications/inspection.py) · [Period and row proofs](ca_applications_reflect.md#6-a-state-inspection-protocol-suggested-by-the-instrument)

**One tick apart.** Start the 3×3 field at word 8. Activate site 3 at tick 0 and site 1 at tick 0 or 1. The simultaneous pair merges at site 4 on tick 1. After drain, the words are 146 and 418. Send sixteen isolated pulses from the southwest. Number north ports `0,1,2` west to east and east ports `3,4,5` south to north.

```text
0–4 s    A     0 2 4 5 1 3 2 5 0 4 2 1 5 3 4 1
4–8 s    B     0 4 5 2 1 3 5 4 0 2 1 4 5 3 1 2
8–12 s   A+B   A one octave lower, B unchanged
```

Ten positions changed. The two loops use each pitch equally often **across versions**, with counts `2,3,3,2,3,3`. Across all 512 initial fields, the number of changed positions and number of cases were `0:296, 6:24, 7:32, 8:32, 10:64, 11:64`. A change occurred exactly in the 216 cases with a merger. Pitches, timbre and the five-per-second playback clock are external. The 192,000-sample mono WAV reproduced byte-for-byte locally. Comparing sinusoidal energy at the six assigned frequencies recovered both solo sequences.

**Can exit order identify the initial program?** Compare every isolated walk to tick simulation with an additional outward-facing border, then follow the validated transitions. A prefix class groups all initial fields producing identical ordered ports. Count classes until all states separate. The minima below apply to the prescribed repeated southwest input with a known start time and resolved exit ports.

| Square | Initial states | Shortest identifying prefix | Classes one pulse earlier | First full restoration | Classes from side alone / travel time alone per cycle |
|---|---:|---:|---:|---:|---:|
| 3×3 | 512 | 11 | 508 | 16 | 294 / 112 |
| 4×4 | 65,536 | 21 | 65,512 | 32 | 32,870 / 14,272 |

Pairs `134,150` and `16590,17614` respectively tie up to the preceding pulse. A separate calculation refined classes by `(port, successor class)` and obtained the same prefix counts. On 3×3 the best possible numbers of distinct states using a fixed grouping of the six ports into one through six symbols were `1,320,480,512,512,512`. A pitch histogram alone identifies nothing at full period.

**Readout errors.** Full words have minimum Hamming distance four on both sizes. Any pair differing in at most three positions must agree throughout one of four disjoint quarters. Group by each quarter and check every pair in each bucket. There were 1,856 and 499,184 comparisons including repeats; none was below four. States `2,10` differ exactly at positions `0,2,8,10`; states `1,8929` at `0,15,16,31`. This permits correction of one misreported exit when clock alignment and the machine itself are intact. The 3×3 decoder checked 41,472 clean or singly corrupted observations. Halfway between two distance-four words, two errors are ambiguous. Lost pulses, an unknown time origin and internal faults are outside that guarantee.

**Scale attack.** The alternative row protocol recovered and restored all 74,954 fields for `1≤width,height≤4`, plus four 8×8 examples. Its train generator gives the following exact resource counts. The last two rows are arithmetic evaluations only.

| Width × height | West launches | Scheduled ticks, including detector drain |
|---|---:|---:|
| 3×3 | 30 | 35 |
| 4×4 | 72 | 79 |
| 8×8 | 2,544 | 2,559 |
| 16×16 | 1,491,360 | 1,491,391 |
| 90×120 | 224,299,499,530,135,287,047,468,248,792 | 224,299,499,530,135,287,047,468,249,001 |

Use small tiles where internal state is inaccessible and exit instrumentation is available. The present AIE encoding already returns state maps. Reading those maps is the direct choice there.
