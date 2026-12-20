# Red team: experimental record

[Decision rules](ca_redteam_reflect.md) · [Findings](ca_redteam_synth.md)

The initial decision rules had SHA-256 `9bb74b0e410eb1732f33213c32c232dd921919969f0b093a87c3d55189d70fcc`. The files and dates are local records, without an independent timestamp. The new runs have separate source, plans and evidence.

## First CPU challenge

The [first capture](../research/ca_redteam/moto/stdout.txt) showed a grouped event win in 48/48 shuffled pairs. It also showed 47/48 grouped wins on the restricted stream where the question counts tied. Teaching still differed by 15 visits per instrument. Compiling the fixed links made the original recommendation to change to events after training untenable as a general prescription. These results motivated another control.

## Follow-up protocol before a second CPU measurement

Keep the same handset restrictions and verification requirements. Run the existing event loop. Use 24 blocks, one warm-up, both orders and adjacent pairs with the first member alternating. Retain every duration. The two attacks use different timing boundaries:

1. **Remove teaching entirely from the timed region.** Use the actual state after one or two lessons. The four words from the original restricted control tie at lesson one. All 16 bytes with complementary upper and lower nibbles tie at lesson two. Each target gets 1,024 requests. These tied requests defer. In separate pairs, replace every 64th word with zero, which forces a decision and costs less in the grouped layout. Pin-reverse the logical stream for the other lesson order. Preflight must show equal query visits and copies on the tied stream, and strictly lower grouped totals on the perturbed stream. A repeatable difference with equal counts defeats an explanation relying on their totals alone; a negative paired median on a perturbed stream defeats a universal time ordering by counts.
2. **Charge all training and hold useful answers fixed.** Compare two lessons against four in the same layout. After two low-index observations the remaining two pins are four positions apart. The 16 bytes whose halves match already decide every request. Use those words cyclically and transform them with the lessons for the second order. Time 1,024 requests per instrument, then separately 16 requests per instrument with 64 fresh calibrations per target to keep the panel size at 8,192. Reject a comparison if any output differs, defers or rejects. Assess total visits and elapsed time separately.

The first control is a deliberately narrow diagnostic. The second measures the value of extra calibration in a service where the answers are already known. No claim of random workload sampling is intended.

The text above had SHA-256 `3e713e6b5784f9cf5db390e660c1b59c48f92c7dd51ef7c59dbbafc47e34fa2e` before the follow-up run.

## What the CPU actually did

[First run](../research/ca_redteam/moto/run.json) · [Raw output](../research/ca_redteam/moto/stdout.txt) · [Follow-up](../research/ca_redteam/isolation/run.json) · [Raw output](../research/ca_redteam/isolation/stdout.txt)

Both were new native programs, executed one at a time on CPU 6 of the same Moto. Both completed with the Android shell UID 2000, SELinux enforcing, battery temperature readings of 23.0 °C before and after, and cleanup of their temporary executables. Each program passed a host build, an AddressSanitizer/UndefinedBehaviorSanitizer build and a Python trace comparison before launch. These trials made no driver submissions and measured no energy.

Each panel served 8,192 paired requests. The first program recorded 1,536 panels; the second recorded 768. The 18,874,368 timed requests include many repetitions. One process per protocol, 24 blocks per process, one phone. The 24 observations are paired by block. Every layout or treatment ran first 12 times and second 12 times. No outliers were removed. Reported medians are midpoints of the central two values. A positive difference means the second named treatment was faster. The timing clocks bracket the computation in memory. Generating the requests, preparing reference outputs, validation, printing and process startup are excluded.

The two original measurement files [also replayed](../research/ca_work/verify.py). They used separate builds for the two lesson orders. Here both orders run inside each binary. “Low first” means `AA CC F0 69`, with the grouped layout on reversed pins. “High first” means `F0 CC AA 69`, with grouping on straight pins. A pair always receives the same logical lessons and requests unless the comparison explicitly changes the amount of teaching.

### Does the layout result depend on counting up from zero?

The [first driver](../research/ca_redteam/trial.c) reuses the original event interpreter and generic scanner. The shuffled condition gives each sweep a deterministic permutation of all 256 bytes, changed by block and sweep. For each layout the full-sweep visit and copy totals are invariant under these permutations. The first three rows below are groups of interleaved requests. The last postpones every request until teaching ends. Values are **spread minus grouped** elapsed nanoseconds per event panel.

| Workload | Low first: paired median; wins/ties/losses | High first: paired median; wins/ties/losses |
|---|---:|---:|
| Ordered | 156,884.5; 24/0/0 | 155,346.5; 23/0/1 |
| Shuffled | 172,846.5; 24/0/0 | 160,808; 24/0/0 |
| Restricted to four tied words | 40,961; 24/0/0 | 37,731.5; 23/0/1 |
| Postponed | 423.5; 12/0/12 | 1,346; 13/1/10 |

The shuffled advantage ranged from 143,077 to 184,000 ns for low first and 142,076 to 176,538 ns for high first. The paired thread CPU medians were 172,808 and 157,615.5 ns. The new ordered run includes an elapsed reversal of 5,156,077 ns. The grouped panel in block 3, slot 36 took 7,597,000 ns elapsed and 2,332,846 ns of thread CPU. The capture does not identify the cause of that gap. The thread CPU comparison favored grouping in all 48 ordered pairs.

Across the same blocks, layout, and lesson order, ordered event execution beat shuffled event execution in 94/96 elapsed comparisons. Both performed the same total logical work per complete sweep. Changing the order changes the sequence of values presented to the program. The direction of the grouping effect survived; its magnitude depends on more than the number of visits.

### Can a faster fixed method remove the executor crossover?

Yes. The [generator](../research/ca_redteam/trial.py) emits the same eleven ticks per polarity with the 28 known source, delay and destination constants in the query code. It retains the generic scanner for lessons. The compiler can simplify static expressions. The method receives no selected pin, live mask or answer. The untimed checks compare ordered hashes of active, switch and pending fields, counts, complete answers and the final fields between all three cellular methods. Every timed cellular panel checks the entire output and final fields outside the clock. The conventional baseline has no cellular field to check.

| Elapsed wins out of 96 within each workload | Ordered | Shuffled | Restricted | Postponed |
|---|---:|---:|---:|---:|
| Generic scan over events | 95 | 96 | 96 | 0 |
| Specialized scan over events | 96 | 96 | 96 | 96 |
| Specialized scan over generic scan | 96 | 96 | 96 | 96 |
| Conventional mask over specialized scan | 96 | 96 | 96 | 96 |

In the postponed comparisons the specialized scan saved a median paired **1,150,115.5 ns** over events. Across the 384 panels per method, median elapsed times were 2,253,538.5 ns for events, 2,172,692 ns for the generic scan, 750,462 ns for the specialized scan and 4,923 ns for the byte mask. These pooled medians describe this particular mix. The table compares methods on matching workloads. The extra implementation moves work into compilation and makes code specific to one clock. A system that needs arbitrary changing clocks must account for that constraint.

## Equal counts with teaching completely outside the clock

The [second driver](../research/ca_redteam/pairs.c) takes real trained fields after one or two lessons. It runs 1,024 requests per target continuously, with no further lessons timed. Every request in the unperturbed control defers. It tests the execution mechanism; it would be an unhelpful service on its own.

| Prefix and inputs | Visits, spread / grouped | Fired copies, spread / grouped | Low first, median ns saved | High first, median ns saved |
|---|---:|---:|---:|---:|
| One, tied | 425,984 / 425,984 | 163,840 / 163,840 | 51,807.5 | 56,731 |
| Two, tied | 344,064 / 344,064 | 98,304 / 98,304 | 45,616 | 45,961.5 |
| One, every 64th word zero | 425,856 / 424,704 | 163,840 / 163,072 | 64,230.5 | 65,192 |
| Two, every 64th word zero | 343,936 / 343,168 | 98,304 / 97,792 | 57,269.5 | 55,807 |

The grouped layout won **96/96 with tied counts**, and another 96/96 with the perturbation, on both clocks. The perturbation gives 128 correct definite answers and 8,064 deferrals per panel. Each tied stream fixes the input count, scheduled ticks, visits, fired copies and returned status. For example, after one low-index lesson with target 0 and byte `0F`, both circuits use 52 visits and 20 copies. At tick two (zero-based) of the complementary presentation, the spread circuit has four occupied sites and the grouped one has two. Their activity distributions over time differ. Branch outcomes, site indices and memory references can differ too. We measured no individual processor counters. This defeats an explanation using just the two totals. It leaves open how much of the earlier elapsed saving came from fewer events.

## Extra lessons can cost more than they save

This is the test that compares **different levels of knowledge with the same useful answers**. After two lessons, every pair of surviving pins agrees on all 16 words used here. The other two lessons identify and check the individual pin. All sessions start blank and pay for their lessons. Every panel contains 4,096 true and 4,096 false responses, all correct. No deferrals. The 16-request panels repeat the fresh-session experiment 64 times per pin. A pair always uses the same number of fresh starts.

| Requests per calibration | Pin layout | Lesson order | Two-lesson visits | Four-lesson visits | Median paired ns saved by four |
|---|---|---|---:|---:|---:|
| 1,024 | Straight | Low first | 338,960 | 275,932 | 310,692.5 |
| 1,024 | Straight | High first | 289,688 | 275,812 | 81,923 |
| 1,024 | Reversed | Low first | 289,688 | 275,812 | 82,999.5 |
| 1,024 | Reversed | High first | 338,960 | 275,932 | 310,307.5 |
| 16 | Straight | Low first | 533,504 | 628,480 | −588,924 |
| 16 | Straight | High first | 476,672 | 620,800 | −815,461.5 |
| 16 | Reversed | Low first | 476,672 | 620,800 | −814,077 |
| 16 | Reversed | High first | 533,504 | 628,480 | −586,769 |

Four lessons won 96/96 long comparisons and lost 96/96 short comparisons, on elapsed and thread CPU time. We measured two service lengths. There is no measured elapsed break-even point between them. The original [27 or 28 requests](ca_work_turbo.md#placement-and-workload) refers to logical visits for zero versus four lessons on a different workload.

## Can the instrument answer safely before recovery?

[Fault and intervention code](../research/ca_redteam/attack.py) · [Decision proofs](../research/ca_redteam/Audit.lean)

The interleaved instrument emits answers after **each lesson**. The recovery circuit only authorizes a pin after **two complete rounds**, each containing four lessons, and writes its final decision after three. Combining the strong conclusions for these different clocks would be unsafe.

Invert one majority in the first round by supplying three identical incorrect samples there. Every other majority is correct. Score the four interleaved sweeps against the actual pin. Each row below covers all eight pins, one layout, 8,192 requests. The other layout returned exactly the same statuses. Counting it twice would inflate the sample.

| Inverted lesson | Correct decisions | Wrong decisions | Deferrals | Rejections |
|---|---:|---:|---:|---:|
| None | 5,376 | 0 | 2,816 | 0 |
| First | 1,664 | 1,664 | 2,816 | 2,048 |
| Second | 1,792 | 1,536 | 2,816 | 2,048 |
| Third | 2,304 | 1,024 | 2,816 | 2,048 |
| Fourth | 3,328 | 0 | 2,816 | 2,048 |

There are **4,224 wrong decisions among 13,312 definite responses** across the 32 faulty streams. For pin 0 with the first majority inverted, byte `01` already yields zero instead of one after the first lesson. The learner makes 16, 64 and 128 wrong decisions before the fourth lesson forces rejection. If the first **two** majorities are inverted together, a valid code for pin 3 survives. This execution gives 336 wrong decisions while matching the clean pin-0 teaching visits, query visits, deferrals and rejections at **every stage**. Both are examples of one corrupted observation round. The separate three-round recovery still works if the other two rounds are correct.

Under that fault model an arbitrary first round can be followed by two correct ones for *any* target. Only `00` and `FF` are safe definite answers across all eight possible pins before any trusted evidence. The actual recovery program withholds authorization during that period. It makes no provision for revoking answers already issued by another service.

### A correction to the earlier disagreement argument

The [original recovery discussion](ca_work_reflect.md#recovery-contract) says either disagreeing bank could be faulty. That is true of two **different valid** codes. With one fault allowed, an empty bank is a certificate of which round failed. The other bank must be correct.

Among all 256 ordered two-word prefixes, 64 are impossible under the budget, 136 identify one possible true pin and 56 leave two. Counting complete histories within the budget gives 368 cases. The actual checkpoint released 128 correct identities. Of its 240 holds, **128 already had a unique answer** and 112 were genuinely ambiguous. All 368 still finished correctly. The existing checkpoint reports the intersection of the two pin sets. Empty versus valid, and valid versus a different valid, both produce zero. No decoder of that checkpoint alone can recover the lost distinction. Using the extra evidence requires a changed interface; no revised circuit is claimed.

## What is frozen, and what actually drives the answer?

The raw observations are compressed. The 4,096 possible input histories per bank led to 16 drained fields, each shared by 256 histories. The evidence left in a bank is a summary. Erasing just the eight record bits after clean calibration left every active and pending query bit identical in all 16 pin/layout runs, with all 4,096 answers still definite. Erasing the working bits instead yielded 4,064 deferrals and 32 decisions. These are deliberate state substitutions outside the intact protocol.

### Remove the record writes throughout learning

The [bypass experiment](../research/ca_redteam/ablation.py) tests necessity. A blank exclusion switch `R` sends its first arrival north to `W` one tick later. No timed wire reads `R`. Move the timed destination from `R` to `W` and add one tick of delay. Leave every `R` blank. Check that the new injection uses a legal, unoccupied port. Model both pending and injected pulses: the original northbound delivery appears in the local pending plane, the alternative in a scheduled copy. Check that this is the only pending difference. Compare all active and persistent bits outside `R` on every tick.

| Separate simulation | Histories | Compared ticks | Visits removed | Subsequent or interleaved requests checked |
|---|---:|---:|---:|---:|
| All raw bank histories | 4,096 | 544,768 | 30,720 | — |
| Original matched sessions | 64 | 1,450,496 | 448 | 65,536 |
| Three-round recovery | 4,096 | 2,523,136 | 124,560 | 2,304 |

The recovery variant reroutes 200 scheduled copies. Every early tap, final vote and tested output agreed. Subsequent reads use one representative per distinct fresh working field. The bypass preserves working state and the old-bank retirement schedule, and loses the separate immutable exclusion record. It still needs the bank machinery, working switches and delayed snapshot copies. It trades local routing for one extra tick of storage on each redirected copy. No net memory, hardware or time advantage has been measured. The [relay theorem](../research/ca_redteam/Audit.lean) characterizes the local equivalence for every finite input list. A second visit to the same record breaks the equivalence.

## Does a correct final field certify immobility?

No. Delete each one of the recovery program's 1,960 timed copies in isolation for each of eight clean hidden pins. All **15,680** altered circuits ran to drain. This attacks the wiring, outside the guarantee for faulty samples. All banks still remained completely unvisited after their respective retirement ticks.

| Deleted copy destination | Trials | Copy would have carried zero | Active deletions | Trials with a previously written record revisited |
|---|---:|---:|---:|---:|
| Calibration bank | 14,976 | 9,264 | 5,712 | 768 |
| Checkpoint voter | 256 | 128 | 128 | 0 |
| Final voter | 384 | 192 | 192 | 0 |
| Fresh record | 64 | 8 | 56 | 0 |

The 9,592 silent deletions matched every intact tick. Of 6,088 active deletions, 6,032 still selected the correct pin and 56 left an extra survivor. No single deletion produced a sole wrong winner in these clean trials. There were 328 early holds and 320 runs in which the shared voter failed a restoration check. The 768 reactivation cases all occurred **before** the affected bank retired. In 120 cases the final record fields matched and in 48 the entire 356-bit final field and both sets of votes matched.

**Minimal witness, zero-based.** Set the hidden pin to 0 and supply code `8` three times (chronological bits `0001`). Remove link 360, from site 39 on tick 75 to site 36 on tick 76. The intact record at site 35 changes on tick 25. The mutant changes it on ticks **25, 91 and 130**. The two traces last differ at tick 132. Bank A retires at 136. Both authorize pin 0 and finish in an identical state. The scalar and bit-plane simulations agree. The ordinary per-tick audit rejects the mutant. One missing delivery suffices; an end-state comparison cannot certify freezing.

**Different wiring fault.** Swap two destination addresses of the final exclusion links, leaving both links present. All 28 transpositions across all eight pins gave 224 simulations. Every voter output was still correct and the records stayed protected. The 56 cases in which the target moved selected a single wrong pin. Across their subsequent sweeps, 7,168 definite responses were wrong. Checking agreement between the final votes and the *installed* field catches this. A transposition changes two endpoints; it differs from dropping one copy.

## Scope of independent checks

The [offline verifier](../research/ca_redteam/verify_redteam.py) checks a pinned set of 118 prior files, both exhaustive simulation outputs, the two new capture manifests and payloads, and agreement between readers that use the schedule and the explicit timing labels respectively. The CPU preflight trace comparison is against ordered 64-bit checksums, counts, answers and full final states. Per-tick Android traces are not archived. The timing loops validate every response in memory. The new [nine Lean theorems](../research/ca_redteam/Audit.lean) concern the observation model and the local relay. Four deliberate proof mutations fail. These checks do not prove the complete compiler, native binaries, phone clock or a physical write barrier. [Reproduction instructions](../research/ca_redteam/README.md)
