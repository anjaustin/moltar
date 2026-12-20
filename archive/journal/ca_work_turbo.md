# Testing how much work learning removes

**20 December 2026 · [Protocol](../reports/Learning%20and%20computational%20activity.md) · [Predictions](ca_work_reflect.md)**

## CPU timing plan, fixed before Android execution

The initial protocol through its empty results headings had SHA-256 `c27dd3465c9ad4920dc14d96f1ef84cfb9efe547167f6b0f7b8b06b3bd354003`. The [model](ca_work_reflect.md) at that point had digest `edb5fbc4cd3f772166967df0c1697fd886a51e3502b4f5dfc67a64801a118140`. These are local provenance notes, without an external time stamp.

The [benchmark](../research/ca_work/bench.c) runs three implementations: per-event transitions and triggered copies, word-parallel transition with a fixed scan of all copies, and ordinary eight-bit elimination. The conventional baseline serves the same answer protocol. It has no physical wire permutation. Its two runs are a timing control.

One panel consists of eight sessions, one for each hidden pin, with 1,024 answer pairs per session. The driver feeds triplets, clock slots and a byte stream. Each triplet in this timing study has three identical readings. Test two complete session schedules and two query-only controls:

* `between` runs a sweep after each of four lessons. `late` runs all four sweeps after learning.
* `blank` runs four sweeps from zero. `settled` starts from all four completed lessons, with those lessons explicitly outside its timed interval. These two controls have different answers and coverage. Only the two layouts **within** each policy match exactly.

An untimed audit precedes one warm-up panel per combination. Time 24 blocks of 24 panels, once per combination in each block. Members of a layout pair are adjacent. Reverse the pair order in alternate blocks and rotate the 12 method/policy combinations through each pair position. Keep every duration. Primary contrast: straight minus reversed elapsed nanoseconds, paired by block, for the event implementation in `between`. Report all wins and reversals, the median paired difference, and `late` as a control. Also measure thread CPU time. Timing includes state setup for the session, selection of inputs from static encoding tables, teaching where applicable, the scheduler, reading both rails, and storing output bytes. It excludes building tables, process launch, I/O, output validation and telemetry. No subtraction for timer overhead.

Run only as Android shell on the pinned build with affinity limited to CPU 6 for this process. No root, persistent tuning, device driver submissions or changes to charging. The build has no `android.hardware.power.stats.IPowerStats/default` service in the shell check; `dumpsys powerstats` returned no data and `battery/energy_now` was absent. A battery charge counter and instantaneous readings do not isolate this job. Energy remains unmeasured.

The host build and a separate AddressSanitizer/UndefinedBehaviorSanitizer build both passed all 576 timed panels plus preflight. The [launcher](../research/ca_work/moto.py) pins the C source, generated clock, Android executable and all 38,624 bytes of the deterministic output prefix by digest. Inability to reproduce those bytes or a nonzero exit invalidates the phone run.

## Crossover plan, recorded after the first run

In the first phone run the reversed layout won 24/24 interleaved event comparisons, with median paired elapsed saving 142,884.5 ns. The late control won 14/24 and the interleaved fixed scan 12/24. A particular encoding table, branch order or assignment of input byte to physical pins might favor the reversed layout regardless of what was learned.

Change **only** the order of logical lessons and their corresponding answers, from `AA CC F0 69` to `F0 CC AA 69`. Use the same C source, two layout tables for queries, processor, block scheme and time boundaries. Recheck predictions and the sanitized executable before Android execution. The straight layout now puts surviving candidates together. The sign of the primary paired median should reverse. Preserve both runs even if this fails. Only compare layouts **within** each order when scoring matched service: the intermediate questions can have different answers across orders.

## Physical results

The first run and its crossover each finished with battery temperature readings of 24.0 °C before and after. Both ran as UID 2000, on the same Moto build. Each process used a temporary executable with a verified upload digest and a 20-second timeout. The temporary files were removed. The handset was responsive after each test. No new AIE or GPU jobs ran.

| Order | Method and schedule | Straight median (ns) | Reversed median (ns) | Median paired difference (ns) | Paired min to max (ns) | Reversed wins / ties / losses |
|---|---|---:|---:|---:|---:|---:|
| `AA CC F0` | Events, between lessons | 2,436,576.5 | 2,291,961.5 | +142,884.5 | +129,001 to +164,539 | 24 / 0 / 0 |
| `F0 CC AA` | Events, between lessons | 2,259,961 | 2,406,654 | −146,077.5 | −191,076 to −134,768 | 0 / 0 / 24 |
| `AA CC F0` | Events, all questions late | 1,895,577 | 1,895,346.5 | +1,538 | −31,615 to +22,154 | 14 / 1 / 9 |
| `F0 CC AA` | Events, all questions late | 1,897,461.5 | 1,898,807.5 | +2,038.5 | −16,384 to +13,539 | 13 / 0 / 11 |
| `AA CC F0` | Fixed scan, between | 2,178,154 | 2,177,731 | +230.5 | −8,615 to +9,539 | 12 / 0 / 12 |
| `F0 CC AA` | Fixed scan, between | 2,177,615.5 | 2,179,423 | −1,422.5 | −13,846 to +35,077 | 11 / 0 / 13 |
| `AA CC F0` | Byte mask, between | 4,923 | 4,923 | 0 | −3,846 to +3,461 | 10 / 3 / 11 |
| `F0 CC AA` | Byte mask, between | 4,885 | 4,923 | 0 | −3,461 to +307 | 8 / 5 / 11 |

Each row compares 24 matched panels. A panel is **8,192 complete requests**. The fourth teaching drive was always `69`. A difference is straight minus reversed. Each median is the arithmetic midpoint of the two central observations. The median of the paired differences can differ from the difference of the two separate medians. The half nanoseconds arise from that calculation.

**Direction check.** In both orders the layout that grouped the remaining pins won all 12 comparisons where it ran first and all 12 where it ran second. Paired thread CPU medians had the same direction: +144,461 ns and −145,423 ns. The two untrained controls showed an order effect: the reversed event layout won 0/12 when run first and 12/12 when run second in both files. Comparing only runs made in one order would be misleading.

**Execution choice.** Comparing methods within each block and layout, event execution beat the fixed scan in 0/96 interleaved comparisons and 96/96 post-calibration comparisons. The query-only controls gave 0/96 from blank and 96/96 after identification. From blank a session cost 72,952 visits and 36,352 fired copies. From a settled state it cost 33,792 and 6,144. For the first order on straight pins, median event wall times were 3,867,038 and 1,890,653.5 ns per panel respectively. These last controls have different outputs: the blank system can decide only two requests per sweep, the trained system all 256. A practical byte-mask decoder beat both cellular implementations. None of these comparisons measures energy.

The reduction in visits and fired copies predicts the direction of the primary change. The experiment cannot isolate a universal time per event. Memory references, instruction scheduling and branch behavior also change. The block observations share hardware, inputs and one process per order. No independent-device confidence interval is implied.

**Evidence checks.** [First metadata](../research/ca_work/moto/run.json) · [First raw output](../research/ca_work/moto/stdout.txt) · [Crossover metadata](../research/ca_work/crossover/run.json) · [Crossover raw output](../research/ca_work/crossover/stdout.txt). The three generated header lines that changed contain drives, sensor triplets and teaching inputs. The C source, routing and query input tables were identical. Each native preflight emits all 32,768 reference statuses, then 128 trace checksums, transition totals and fired-copy counts. Its two execution methods compare every output byte against the conventional baseline. A 64-bit rolling checksum covers both halves of each active, switch and pending field, in order. The checksum is a regression aid; complete native per-tick traces were not archived. The [host replay](../research/ca_work/bench.py) recalculates all those checks. A [second reader](../research/ca_work/read_times.py) uses explicit sets of logical pin indices, verifies metadata and payload digests, reconstructs the rotation independently and checks the paired counts. Neither reader rewrites measurements. The two files include 1,152 timed panels, **9,437,184** requests checked in the native processes. The draws deliberately repeat the same finite workload.

## Matched activity

[Counting program](../research/ca_work/costs.py) · [Clock and switch engine](../research/ca_work/circuit.py) · [Earlier learner](../research/ca_routing/identify.py)

In both orders there were eight hidden pins, two placements and two request schedules: 64 complete simulated sessions across both orders. The original site-by-site simulator and a grouped bit-plane implementation agreed at every one of 1,450,496 ticks. Each of the four lessons has its own 34-tick window including drain, so a session spends 136 ticks on teaching. The original uninterrupted four-lesson fixture used 133. A session has 22,664 ticks, 57,968 scheduled copies and 16,536 external launches in either layout. Across these sessions there were 9,410,880 protected record bit-ticks and zero reactivations.

| Interleaved session per pin | Scattered | Grouped |
|---|---:|---:|
| Visits on the first sweep | 14,048 | 12,416 |
| Second | 10,624 | 9,856 |
| Third | 8,448 | 8,448 |
| Fourth | 8,448 | 8,448 |
| All questions | 41,568 | 39,168 |
| Teaching visits (two label classes) | 695 or 704 | 680 or 689 |
| Question copies carrying a pulse | 11,776 | 10,176 |
| Teaching copies carrying a pulse | 235 or 241 | 225 or 231 |
| Correct decisions / deferrals | 672 / 352 | 672 / 352 |

Savings per session were exactly 2,415 transitions and 1,610 fired copies, including learning. After postponement both layouts had 33,792 query visits, 6,144 actual query copies and 1,024 correct decisions. The 15 teaching transitions and ten teaching copies still differed. Footprint is another measure: for four pins the interleaved session touched 84 sites in **both** layouts. A site can stay in use but change less frequently.

Across the eight pins the first sweep saved `0,6,9,12` visits on `256,1280,256,256` questions respectively. The second saved `0,6` visits on `1024,1024` questions. All later questions tied. The histogram is the same with either logical lesson order after assigning “grouped” to the appropriate layout.

### Placement and workload

**Exhaustive scoring.** Score all 40,320 placements using the [block formula](ca_work_reflect.md#generalization-after-the-crossover-test), checked against the per-question law on every size-two and size-four subset. Total the tree visits on the first two sweeps over all eight targets. There were 12 distinct totals. The minimum of 79,872 was attained by 128 placements; 4,096 attained the maximum of 99,072. This is an enumeration of logical costs. Only the two named layouts were timed.

**Break the blanket recommendation.** The first low-index-bit response is zero, so logical pins 0, 2, 4 and 6 remain. On logical byte `05`, both layouts below defer. Reverse-index placement `[0,4,2,6,1,5,3,7]` uses 52 visits. Placement `[0,4,1,5,2,6,3,7]` uses 46. These lists map logical pin to physical position. Both keep the survivors in the same contiguous half; the latter also places the two ones together. A uniform-sweep optimum need not minimize this particular service.

**Charge for training.** Repeatedly request all zeros and its complement. Every nonempty state already gives the right answer. The blank machine needs 59 visits per pair, the identified machine 33. With training charged, the first strict cumulative saving occurs on pair 27 for teaching costs 680, 689 and 695; it takes 28 for cost 704. The [regression](../research/ca_work/test_work.py) runs both circuits continuously through that crossing. This is a logical count on an intentionally easy request. A constant response would be adequate for this workload alone.

### Removal and scaling

Initialize both the exclusion and working bits directly for all 256 subsets. This intervention includes states outside clean training. Run all 256 bytes and their complements in each state. Both simulators agree and all 65,536 visit counts, fired-copy counts and responses match the independent laws. Compare each state with every one-pin deletion. Counts below include deletion of the last pin, a failed calibration.

| Visits saved | Paired requests | First presentation alone |
|---:|---:|---:|
| 0 | 0 | 131,072 |
| 2 | 65,536 | 32,768 |
| 5 | 86,016 | 43,008 |
| 8 | 75,600 | 37,800 |
| 9 | 34,992 | 17,496 |

The strict result requires the complementary phase. One-rail requests where the removed leaf sees a zero are counterexamples. A repeated label that leaves the candidate set unchanged need not reduce anything.

Run the reader on `n=2,4,8,…,1024`. For each size use five initializations (all, even, lower half, pin zero, empty) and six inputs (zeros, ones, bit zero alone, its complement, even, odd). Some coincide on the smallest field. All 300 trials matched the formulas. The scalar implementation cross-checked sizes through 128. On 1,024 pins the fully eligible alternating word took 11,254 visits, the identified machine 3,102 and the empty one 3,072. Even the identified machine spends 3,072 of those visits touching leaves. This scale test uses synthetic settled states and has no corresponding device timing.

## Where the archived accelerators disagree

[Reader](../research/ca_work/evidence.py) · [PowerVR bytes](../research/ca_routing/physical/parity/gpu.xz) · [AIE captures](../research/ca_routing/paired/)

**PowerVR.** Each of 1,024 training histories has a corresponding lane with the connections to the exclusion records interrupted. For the 16 questions following two lessons, count every occupied switch and independently verify it by XOR of the before and after switch maps. Among 16,384 paired question windows, 12,288 used fewer visits with learning enabled, 3,808 tied and **288 used more**. The affected windows were all the first question, byte zero. A write on tick 50 propagates through W on 51 and visits terminal V on 52. The 384 such visits enter the nominal question interval. The terminal has no outgoing path or scheduled copy at that instant. The archive contains 570,624 visits in the intact windows, 645,120 in the controls.

Charging those exact arrivals to teaching gives 12,288 reductions and 4,096 ties. Complete-history totals remain 723,936 versus 799,488 visits; 960 histories saved work and 64 tied. On the 6,312 determined, unseen questions answered correctly by **both** lanes, 3,648 had lower query-only activity and 2,664 tied. Another 2,712 determined unseen answers were wrong in the cut lane. One survivor took 528 query visits per sweep, two took 560 or 572, four took 630. A single hardware dispatch included all lanes, so this yields no separate timing per cohort.

**MediaTek AIE.** Five archived two-tick frames have 108,000 logical site updates and 9,328 visits. Per-tick visits were `1344,1169,1043,981,933,895,828,777,715,643`. The decline includes pulses leaving the field and merging. Each frame still returned 1,717,200 bytes. In the 32 matched tile pairs, compare all visits within each 11×11 tile through tick 9 with record directions intact versus diverted. Intact had two fewer in three pairs, one fewer in four, a tie in 24 and **one more** in one. Teaching `01→0`, asking `11`, gave the same positive result with 50 versus 49 visits. This disproves a claim about arbitrary cellular learning computations. No extrapolation through the [known late packing failure](ca_physical_synth.md) is warranted.

## Can old banks stay completely still during recovery?

[Circuit](../research/ca_work/recovery.py) · [Contract](ca_work_reflect.md#recovery-contract)

**Construction.** Three 92-switch fixtures, a shared 12-switch voting rectangle and a fresh 68-switch bank total 356 switches. A complete run takes 616 ticks, 576 external launches and 1,960 scheduled links, of which 752–774 carry pulses. The maximum delay is 473 ticks; at peak 96 source-to-destination copy slots span the same clock boundary, including slots carrying zero. This is additional storage and routing. The visit range over all transcripts is 2,562–2,601.

1. Teach bank A, then visit every working switch on two consecutive ticks. If the pin is eligible its terminal fires on the first available tick. Otherwise it fires on the second. Schedule copies before retirement. Every switch in A is now protected, starting at tick 136.
2. Repeat for B. Retire B at 272. For each pin the three-row voter receives A's and B's eligibility signals plus a fixed zero. The eight sequential taps say which pin, if any, has two witnesses. The last tap is at tick 369. A disagreement withholds authorization. These taps are an observation interface; the experiment always proceeds to C.
3. Retire C at 512. For each pin vote on the **exclusion** signals from A, B and C. Only that vote may drive the new record, which updates its working copy by a northward departure. The last vote is at tick 609. All paths drain by the end of the schedule. No choice of winning pin is supplied by the driver.

**Coverage.** Enumerate all 4,096 raw histories of one bank. All histories sharing four majority bits leave the same drained field. Only later snapshots leave the bank. Then enumerate the 4,096 triples of four-bit majority transcripts with one representative per transcript per bank. This factors the input space using an observed equivalence; it does not claim to have executed every 36-bit history. The independent scalar simulator rechecked one full training trace for each distinct final working field and the subsequent query sweep for each. The later query program has destinations only in the fresh bank. All 2,304 byte requests across the nine distinct working fields returned the correct decision or rejection.

There were 124,560 record writes and zero reactivations across 37,775,208 later record bit-ticks during recovery. From retirement to drain the complete old regions had zero visits across 349,700,096 site-ticks. The nine executed query sweeps added 13,989,888 protected old-bank site-ticks with zero visits. The record and bank measurements overlap and should not be added.

**Fault budget.** Across the 4,096 triples, 128 permitted early release, 368 chose a final pin and 3,728 rejected. Score each triple separately against each possible true pin. For a fixed pin there are `1+3·15=46` majority histories with zero or one faulty round. Across eight pins all 368 recovered correctly. Of these, 128 authorized after two and 240 withheld that authorization. The first bank was confidently wrong in 56 and empty in 64. With **exactly two** faulty majority histories, 5,232 rejected and 168 accepted the wrong pin. These are exhaustive counts under a stated fault definition.

**Interventions.** Write observations in chronological order. Pin 0 produces `0001`; pin 3 produces `1101`. For `1101,0001,0001`, A chooses pin 3, the checkpoint holds, and the final bank selects pin 0. Cutting just the final record connection for pin 3 leaves both 0 and 3 eligible. For `1101,1101,0001`, both checkpoint and final bank back pin 3. In all three cases the intact history can stay frozen. Frozen history is compatible with error. This is scheduled redundancy for a stationary wire, without a mechanism for detecting that the physical device itself changed.

**Verification scope.** [18 Lean theorems](../research/ca_work/Work.lean) cover the gate's actual transitions, the sibling-path model and bounds, the cost of a lone survivor, the Boolean rules for recovery, the impossibility of always resolving a disagreement from two reports, and the equivalence of per-tick stability and no visits under XOR. The checker audits axiom use and rejects seven deliberate source changes. The placement proof, compiler wiring and native execution do not have an end-to-end Lean proof. [Reproduction instructions](../research/ca_work/README.md)
