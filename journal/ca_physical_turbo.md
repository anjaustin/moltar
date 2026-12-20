# Physical cellular experiments: measurements and challenges

[Findings](ca_physical_synth.md) · [Mathematics and wiring](ca_physical_reflect.md) · [First archive](../research/ca_routing/physical/manifest.json) · [Two-tick archive](../research/ca_routing/paired/manifest.json)

## Reproduce without a handset

From the repository root. The first two commands need only Python's standard library and the capture directories. Neither reader imports a simulator, launcher, candidate compiler or predictions. The next four reconstruct input programs and compare complete payloads to predictions. None contacts a device.

```sh
python3 -B -I -S research/ca_routing/physical_audit.py
python3 -B -I -S research/ca_routing/paired_audit.py
python3 -B -S research/ca_routing/native.py
python3 -B -S research/ca_routing/paired.py
python3 -B -S research/ca_routing/gpu.py
python3 -B -S research/ca_routing/gpu.py --parity
python3 -B -S -m unittest discover -s research/ca_routing -v
python3 -B -I -S research/ca_routing/check_proofs.py --mutations
```

The [proof checker](../research/ca_routing/check_proofs.py) runs `lean --stdin`. Supply `--lean /path/to/lean` if needed. It appends axiom queries in memory, then applies each deliberate change separately to the original text. No file is rewritten.

Python 3.9.6: **64 routing tests passed**. Lean 4.23.0: **158 named theorems in eleven files**, including 48 learning results and 15 on locality, paired updates and bare-grid learning. Checking `#print axioms` for every named theorem found only `propext`, `Quot.sound` and `Classical.choice` where needed. All seven deliberate learning proof mutations failed: remove the north path from the record, shift the write detector one tick, swap the parity sample time, remove a right input from OR, duplicate the true branch of the table compiler, reverse negative-example elimination, change candidate 6. See §4 for another six mutations. Ruff passed. The original AIE [challenge audit](../research/aie_file_input/audit.py) still verified its 12,020,400 bytes and IRQ 591→598.

### Evidence ledger

Two manifests cover 30 files (392,950 bytes) and 10 files (86,004 bytes), respectively, excluding the manifests themselves. Their SHA-256 values are pinned separately in the independent readers. Each AIE `.xz` expands to one line of sanitized trace metadata followed by the native client's unchanged reply. Each GPU `.xz` expands to a native OpenCL report line followed by the complete output allocation. Programs are deterministic and reconstructed locally. Raw system traces, original vendor binaries, device serials and private user data are excluded. Hashes detect changes relative to these files; there is no third-party timestamp or remote attestation.

| Artifact | SHA-256 |
|---|---|
| [Manifest](../research/ca_routing/physical/manifest.json) | `1352d360104c60982fd239652dddd13f3cddbf5047db359f3790a6fd989757e9` |
| [AIE predictions](../research/ca_routing/physical/predictions.json) | `23766cf8a9c2cb76759812fc3a4315a2e3a83c12830c0cbb16a5fe10d0d67d9f` |
| Original cellular coefficient patch | `285e7b6dd606a305394db2476292bff803bf22ae32cb7d2d5f3a3c723b9d186d` |
| Full patched coefficient buffer | `92e25d9f8f34c08ddc2b2fcabfe8bd977b48305edcd7a4179949a1ed4e127fff` |
| Unchanged FDVT client | `f3df99918b3c4fcb3c4809999ecf0dae22838a4c3a11981579fa82517999a3bd` |
| [Controller and disjunction predictions](../research/ca_routing/physical/gpu.json) | `d5adc72ed318a8214739ceb989fdf298bc1630bcd6c038c3644a708dee5fbf22` |
| [Parity predictions](../research/ca_routing/physical/parity/gpu.json) | `1cdf72cf189d0c304195be79c037006d7501aba9f8a54ed7fd3e04e8406e621a` |
| OpenCL client in all three runs | `538a6ae7d1fcc324cab2fad6ffdf9fb0c5949b2cd2d0b28462d2463f9587704e` |
| [Two-tick manifest](../research/ca_routing/paired/manifest.json) | `9372da701b2072493bd728ee4ac379ab8c1dfcba7c435d4e7dc9f27a0b34c291` |
| [Two-tick predictions](../research/ca_routing/paired/predictions.json) | `15621a8f08d6e0927e88fa22bf72020104b3e57ec4e55d9cff456cd93717b1ee` |
| Two-tick coefficient patch | `75c34439308bf91fd4d093dbd0bef8a9a0068103a52450def5d8b39761503c36` |
| Two-tick full coefficient buffer | `438c3788cbc8ec4dea0a5a8b063f36dbbb1270c3b7ba3270fc7cc91d14a2c2a1` |

## 1. Native AIE execution

Moto G Power 5G (2023) XT2311-4, `devonn`, Android 14, `U1TO34.1-157-5`, build `2804ae-5eee1`. The [launcher](../research/aie_file_input/devonn.py#L70-L95) checked the fingerprint, the three vendor libraries, kernel module file, loaded module build ID, SELinux enforcing, completed boot, battery temperature below 40°C and idle FDVT and ISP modules. We used the existing `su` access and the unchanged build-pinned client. The hardware series began and ended at a battery reading of 26.0°C. No user images were used.

**Before launch.** The [scalar calculation, binary scatter and independent array implementation](../research/ca_routing/native.py#L196-L235) agreed on the ordinary cellular frames. The scalar and array calculations also covered the deliberate coefficient change. The matched vendor ELF under ARM64 emulation supplied the factory weights, enabling a full-buffer digest for both patches. Emulation also verified the request setup for each patch. A fresh offline regeneration after the run matched the original prediction file byte for byte.

**Live chain.** Every tick consumed the measured loop-66 pulse and orientation channels. The host absorbed pulses outside the rectangles, inserted predeclared external launches and copied previously observed occupancy for the wired learners. It checked the next inputs against the sealed digests before submission. The first 1,440 sites have no inter-tick launches or masks. [Independent replay](../research/ca_routing/physical_audit.py#L37-L104) decodes the raw luma of each request from the actual returned pyramid. It checked **183,600** returned orientation bits across all 17 boundaries and the unmodified pulse region. Offline interventions on either returned channel changed the corresponding next input byte. The coded chain checks the additional wiring across the rest of the field.

| Measurement | Observation |
|---|---:|
| Setup controls before and after | 2, no AIE interrupts |
| Cellular frames + coefficient cut + repeat | 18 + 1 + 1 |
| IRQ 120, `aie` | 598 → 618, exactly one per frame |
| Sanitized kernel events, including setups | 4,718 |
| First-wait completions, matching dequeues, successful releases | 20 each |
| Full response payloads | 20 × 1,717,200 = **34,344,000 bytes**, all matched |
| Three convolution maps within those payloads | 20 × 1,036,800 = 20,736,000 bytes |
| Final spatial maps within those three | 20 × 172,800 = 3,456,000 bytes |
| Site updates, including intervention and repeat | 216,000; 402 two-arrival mergers |
| Native submission-to-completion interval, min / median / max | 12,180,923 / 12,602,769 / 13,557,616 ns |

These intervals include the vendor detector schedule. The byte totals include repeated planes, inactive channels, borders and zeros. Neither is an isolated layer benchmark.

**Intervention.** Hold the very first input fixed and zero the west-neighbor tap contributing eastbound arrivals. Exactly **258** bytes went from 1 to 0 in final channel 0. Every other payload byte stayed identical. Restoring that tap restored the complete original payload. The first frame covered all 64 binary contexts of the current, west and south sites. The 64 nine-cell instances covered all 16 operations and all four input pairs, with their program fields restored.

**A trace check broke.** On tick 10, the IRQ entered CPU 0 while the client slept in enqueue. CPU 7 resumed the client and exited enqueue **2 μs before** CPU 0 logged the handled exit. An initial checker incorrectly required both interrupt events inside the sleeping interval. We stopped. The native wait, dequeue, release, payload, counter and idle checks were good. We required entry during the sleeping enqueue, a unique handled exit on that same IRQ CPU before dequeue and both within the native interval. All eleven captures were revalidated before continuing from the measured tick-10 output. No tick was resubmitted. The same overlap occurred in `remove-east`, by 1 μs. Six malformed traces were rejected, including missing and duplicate events, a wrong CPU, late entry and an invalid sleep state. [Checker](../research/ca_routing/native.py#L242-L306) · [Negative controls](../research/ca_routing/test_physical.py)

**Training caveat.** For target feature mask `T`, the two negatives were `5 AND NOT T` and `10 AND NOT T`; the held-out query was one of `3,6,9,12`. Together those examples encode the complement of the target, though the labels by themselves need not identify it. On 64 queries there were 48 positive and 16 negative answers, all correct. The 128 record writes were followed by 1,344 frozen bit-ticks. Changing the second label, or withholding both labels, changed the answer on query 3 from 0 to 1 for the zero-mask examples. The first circuit writes its working copy in parallel with the record. These limitations motivated both subsequent controls.

## 2. Bounded autonomous feedback on PowerVR

The [native client](../research/ca_routing/feedback.c#L42-L148) selected a GPU device, submitted exactly one NDRange, waited for its completion event, then read the buffer once. The client ran as Android shell. Root enabled a private filtered Linux trace. The [kernel](../research/ca_routing/feedback.cl) assigns one work item to each of 2,048 lanes. A work item starts at zero, reads a schedule of launches and time/site references, and reads its **own earlier outputs** when a reference is due. The output words are occupancy, updated switches and pending traffic for every tick. Remaining storage retains the sentinel `0xa5a5a5a5`. No per-tick inputs, comparisons or transfers are requested from a host during the dispatch. The accelerator executes a programmed simulation with synchronous logical ticks.

Device `PowerVR BXM-8-256`, Imagination Technologies, driver `1.15@6133110`, OpenCL 3.0. Each dispatch returned exactly 7,864,320 bytes plus its header. All matched the independent per-site simulator, including padding. Two distinct programs used the same binary.

| Dispatch | Logical ticks summed across lanes | Timed copies | OpenCL event end − start |
|---|---:|---:|---:|
| Feedback and disjunction | 281,088 | 334,080 | 20,452,000 ns |
| Same program, repeat | 281,088 | 334,080 | 14,478,000 ns |
| Parity learner and cut | 565,248 | 884,736 | 28,757,000 ns |

The first run's OpenCL event and output passed. Its supplementary system trace failed a completeness check; that trace was discarded. The repeat staged the identical synthetic inputs and outputs in a private temporary directory to exclude USB transfer from the tracing window. The [repeat trace](../research/ca_routing/physical/gpu-trace.json) retained 116 interval events from 1,318 filtered events. The [parity trace](../research/ca_routing/physical/parity/gpu-trace.json) retained 20 from 956. Both show the submitting thread sleeping between GPU driver activity and the end of the OpenCL wait. IRQ 94 is **shared** with other PowerVR activity. The observed 51 and 3 handled pairs are contextual evidence, not counts of our kernels. OpenCL and Linux monotonic timestamps have different origins. No timing or energy advantage follows.

**Controller.** All four-pair prefixes (`4^4=256`) were followed by the same three pairs `11,11,00`. Each history includes startup and six checks, 306 ticks total. A separate last-two-observations calculation scores outputs and the protected counter. The sensor remained correct in every arm.

| Arm, 1,536 checks each | Repairs | Wrong decisions | Wrong forecast issued | Wrong protected counter |
|---|---:|---:|---:|---:|
| All links live | 282 | 0 | 0 | 0 |
| Remove the protected output → working copy link on checks | 303 | 21 | 336 | 45 |
| Remove both disagreement → warning links | 0 | 282 | 399 | 690 |

“Wrong” means different from the specified policy. This measures correct feedback, not whether the source is predictable. The live core made 8,505 switch changes on revisions and **zero** during 47,556 locked rectangle-ticks. Its six auxiliary switches changed 28,369 times during checks.

**Disjunction.** The remaining 1,280 lanes gave five groups of 256 trials. Teacher-selected witnesses: 0/225 unseen errors, rising to 41/225 with updates withheld. Fixed raw examples `1,2,4,8` for all targets: 0/192 unseen errors in both forward and reverse order. Each order incurred 512 pre-update mistakes on the teaching examples. The online arm followed a full permutation of the 16 inputs and made 364 training mistakes in 4,096 examples. Its repeated query was already taught. In this first design a negative strobe can be concurrent with feature launch. The sample at the feature tap depends only on the earlier mask and raw feature. The next design enforces strict temporal separation as well.

## 3. A class learned from raw bits

Each of four parity targets receives the same 256 ordered training pairs, including all repeats. The labels are the only target-dependent launches. Each prediction is issued one tick before the first possible label strobe. All 16 queries follow on the same field. A matched cut removes the links into the exclusion records. The program, including its copy addresses, fits in 997 of the 1,024 available 32-bit words per intact lane. Each of the 2,048 lanes executes 276 ticks. The OpenCL kernel sees one lane's schedule through its own pointers. It uses the lane index only for offsets.

| Unseen-query scorer | Errors / 14,400 |
|---|---:|
| Exact example lookup, default 0 | 7,200 |
| Exact example lookup, default 1 | 7,200 |
| Cut all record writes | 5,400 |
| Retain only the most recent example, OR consistent candidates | 4,320 |
| Conventional first consistent candidate | 2,688 |
| Cellular learner | **2,688** |
| Minimum from observable transcripts | **2,688** |

Of 1,024 intact histories, 384 identified a unique target, 576 left two, and 64 left all four. The 9,024 determined unseen queries included **3,648 with multiple surviving hypotheses**. The other 5,376 unseen queries were balanced ties. There were no errors on either previously taught input. Across the complete 16,384-query population the error fraction was `21/128`; excluding taught inputs gives `14/75`. Pre-label training mistakes per history were 0 in 448 histories, 1 in 480, and 2 in 96. These are censuses, with no extrapolation.

The [independent reader](../research/ca_routing/physical_audit.py) checks each record and its immediate north departure, all subsequent quiet ticks, and equality of complete traces for identical transcripts. There were 2,304 eliminations. Each exclusion site changed once and stayed still. Alongside 565,248 frozen bit-ticks the other sites changed 721,632 times, including 43,776 flips of working copies after their records were set. The equality between the frozen bit-tick count and the total number of logical lane-ticks in this dispatch is coincidental; the first counts individual previously written records in the intact half only.

### Counterexamples and scale checks on CPU

* Contradictory labels `2→1`, `2→0` eliminate every candidate. A later `1→1` cannot restore them. The vote stays zero. This is a failure under noise.
* A stream ending on a positive teaching phase could leave a terminal arrival pending. A long raw input with a shallow tree exposed a similar drain issue. The compiler now reserves the last replay arrival and adds one drain tick if teaching ends the stream. The archived four-bit programs ended in queries; their input and output hashes remained identical. Tested terminal histories through width 16.
* Complete parity banks on one through six raw bits learned from the basis examples and matched all queries for the tested target at each width. The 64-candidate, six-bit instance used 572 sites, 2,032 ticks and 30,440 links in that test.
* All 4, 16 and 256 single truth tables of widths one, two and three passed all 2,120 queries. A fixed bank for `g(a,b) XOR c` with all 16 choices of `g` learned on `c=0` and correctly answered 64/64 held-out queries at `c=1`. Each history used 1,042 sites, 556 ticks and 15,184 copies. There were 32 training mistakes in 64 labeled examples. [Tests](../research/ca_routing/test_learning.py) · [Construction](../research/ca_routing/tables.py)

## 4. Two ticks per AIE frame

[Arithmetic and proof](ca_physical_reflect.md#5-two-ticks-in-one-frame) · [Prepared field](../research/ca_routing/paired.py) · [Direct evidence reader](../research/ca_routing/paired_audit.py) · [Tests](../research/ca_routing/test_paired.py)

The separate series used the unchanged FDVT binary and schedule. Before submission we checked all 512 local inputs, packed weights, scalar and NumPy calculations, raw pulse propagation and both full coefficient buffers using the matched vendor library under emulation. A second offline generation reproduced the plan. After the probe and setup we ran the first frame alone. Its raw luma and output channels showed 1,344 initial visits, 1,169 visits one tick later and 538 sites visited twice. These sites **changed and returned** in one frame. A final orientation alone would have missed both changes.

| Measurement | Result |
|---|---:|
| Successive frames, second-east intervention, repeat | 5 + 1 + 1 |
| Setup controls | 2, neither generated an interrupt |
| IRQ 120, `aie`; sanitized trace events including setup | 618 → 625; 1,770 events |
| First-wait completions, matching dequeues and releases | 7 each |
| Full payload bytes | 7 × 1,717,200 = **12,020,400**, all matched |
| Native submission-to-completion interval, min / median / max | 12,093,462 / 12,272,923 / 12,715,462 ns |
| Logical site updates in the five-frame chain | 108,000 |
| Departures; sites visited twice within a frame, summed over frames | 9,328; 1,241 |
| Mergers on first and second steps of the five frames | 283 and 250 |

We checked **43,200 next-input sites** across four frame boundaries. Each boundary transfers `10,800` orientation bits, `119×90` eastward bits and `120×89` northward bits: **128,760 bit copies** across the chain, plus 840 fixed edge zeros. No later logical inputs or internal boundaries were introduced. The host still checked completion and predictions, packed the image and submitted each new frame. This is a feed-forward implementation of two updates with a new output representation. It does not give the AIE its own scheduling loop.

**Change one logical coefficient.** Changing the constant in channel 2 from `−1` to `−3` suppressed the second east departure. Exactly **433 bytes** went from 1 to 0. The first departures, intermediate states, second north departures, stored switches and every other payload byte were unchanged. Restoring the coefficient reproduced the entire first payload.

### What the two-bit learner did

One `120×90` field contained 64 trials and a separate test of all 512 current/west/south input combinations. The example, the teacher pulse for a negative label and the query all existed at initialization. Geometric delays made them reach the relevant switches at different times. This tests one example and one read; the teacher was already in the initial field. The stricter pre-label trajectory test was on the GPU.

All `4 × 2 × 4 = 32` triples `(example, label, query)` ran both with the record feeding its working switch and with both record directions reversed. The only switch differences at initialization were those two directions. The [independent scorer](../research/ca_routing/paired_audit.py#L117-L170) found exactly the prescribed 16 writes in each arm, followed by **224 quiet record bit-ticks** across both arms through tick 9. Diverting the record departures changed five of the 32 answers. Reading the intact sink at 8 instead of 9 changed 23 answers. In five intact trials both contributions arrived together at tick 9.

Example `11`, label `0`, query `01`: intact tile column 1, row 3. The west gate was occupied on ticks 0 and 1, both records on tick 2, both working switches on 3, and the west working switch again on 4. The sink was occupied at 8 and silent at 9. In column 5 of the same row the two records still flipped at 2, the working switches were quiet at 3, and the sink was silent at 8 and occupied at 9.

Four triples in each arm (`00 → 1`, any query) are inconsistent with every monotone disjunction. Removing those and previously taught inputs leaves **21 distinct unseen questions** in each arm. Giving equal weight to each compatible target gives 48 scored cases. The intact device made **13 errors**, attaining the sum of the minority counts across questions. It made zero errors on 18 determined cases. The diversion made 15 errors including two on determined cases. The 48 cases reuse measured answers; they do not represent 48 independent trials.

### A freeze that failed after the read

The **handset observation ends at tick 9**. We continued the actual final directions and departures with the CPU rule. The dense field drained at tick 182. Later traffic visited 52 of the 128 record sites, including six of the 32 already written. The first such reactivation occurred at 34. Extending the freeze claim to the drain would be false.

For an isolated `11×11` grid all 64 trials drained by tick 14. No record ever received a later visit. To preserve that property when batching, place eight trials on a descending diagonal. The [proof of isolation](../research/ca_routing/NativePair.lean#L131-L159) is independent of the inputs and the running time. On CPU, eight batches reconstructed from the actual inputs agreed with all ten measured ticks inside every trial. The full planes drained at ticks `93,92,94,92,92,93,93,93`, with **zero** late record visits. This consumes eight planes for the same 64 trials. [Continuation and transplant](../research/ca_routing/paired_audit.py#L173-L209)

Six additional Lean mutations failed: weakening the locality premise to `r≤k`, suppressing second east departures, using a nonzero test for the stored switch, routing first east departures into the next frame, reversing one record and sampling one tick early.

## Regenerate inputs offline

Use a fresh output directory per build. The pinned AIE library is external. The [original instructions](../research/aie_file_input/README.md#replay-the-captures-offline) list Python dependencies for NumPy and ARM64 emulation. The GPU build uses Android NDK r27d, arm64 API 34.

```sh
python3 -B research/ca_routing/native.py --predict "$AIE_FDVT_LIB" --directory "$work/forecast"
python3 -B research/ca_routing/paired.py --predict "$AIE_FDVT_LIB" --directory "$work/paired"
cc="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android34-clang"
python3 -B -S research/ca_routing/gpu.py --build "$cc" --directory "$work/controller"
python3 -B -S research/ca_routing/gpu.py --build "$cc" --directory "$work/parity" --parity
```

Only [native_live.py](../research/ca_routing/native_live.py) and [gpu_live.py](../research/ca_routing/gpu_live.py) launch handset experiments in this directory. Each requires an explicit serial and a fresh working directory. The AIE launcher requires the exact original binary, a successful separate probe, and ordered `setup`, `first`, `finish` phases; the probe is a manual precondition. The `--paired` flag selects the second pinned AIE plan for every phase. A one-use recovery specific to the archived tick-10 capture was removed. The GPU launcher accepts only the two pinned plans and their matching binary. Follow the [original safety and completion contract](../research/aie_file_input/README.md#run-on-the-matched-phone). Stop on failure. If completion or buffer ownership is uncertain, do not resubmit, kill the client or start a camera user. No further handset runs are needed to audit this evidence.

After the first series and GPU runs, the AIE count was 618. The two-tick series began at 25.0°C. After it finished both camera modules were idle, SELinux was enforcing, the AIE counter was 625 and the battery read 26.0°C. Temporary programs, staged files and private tracing instances were gone. The global trace switch remained off.
