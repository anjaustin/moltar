# What does changing one internal position control?

**Exchanging the vector at the minute token switched the entire time answer in both directions on all six eligible tests.** The same operation could also change a time attributed to the wrong bus. That distinction matters: we found a cause of the reported number within these replays. The bus that receives the number depends on more information.

## Study 21: isolate what crosses the first two blocks

The [locked test](CAUSAL.md) uses 48 pairs from [study 19](README.md). In each pair, one departure moves from the low minute to the high minute across the other bus. We tested each bus, both timetable orders, two sets of numerals and six questions. K went to Knoll, M to Moss, with K’s route first and routes before the timetable. We chose the subset independently of its answers.

In the [pinned network](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp#L18-L54), blocks 0 and 1 each mix a token with up to two prior tokens through a [gated convolution](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp#L116-L175). The intervening normalization and feed-forward operations act within a position. Consequently, immediately before the first attention block:

* A change at position `t` can affect only `t` through `t+4`. The [probe](splice.c) checked the whole tensor on each of the 48 pairs. Exactly those five rows differed in every pair.
* The row at `t` can depend only on `t−4` through `t`. The edited minutes here were at zero-based positions 77 and 84. The relevant bus labels were at 71 and 79, respectively. **Neither label is in the minute row’s input window.** For 09:08 that window was ` at`, a space, `09`, `:`, `08` (IDs 963, 730, 4905, 535, 4528). The question occurs later.
* For each of the four edited minute values, the 4,096 bytes at `t` were identical across bus, timetable position and question. Across the 480 saved rows (48 pairs × two sides × five positions), the [offline audit](audit.py) found 48 distinct five-token windows and 48 distinct vectors. Equal windows gave equal bytes. Within each panel and endpoint, the five positions respectively took 1, 2, 3, 3 and 3 distinct values. These counts describe the tested windows only.

The [private replay](splice.c) replaces rows at the fourth residual addition, after checking the source is `blk.1.ffn_down.weight`. It lets the rest of the network and subsequent greedy generation run through EOG. A mask of 0 takes every row from the low prompt; 31 takes all five from high. Mask 1 changes only the minute row from low to high. Mask 30 does the reverse from high to low. The mixed states have no reference schedule and receive no factual grade.

For each pair we ran both unmodified prompts and all 32 masks, then repeated masks 0, 1, 30 and 31 from the other prompt. The complete first-position score array and continuation IDs agreed across starts on those controls. Unmodified first-position scores matched the callback-free context. The two uniform masks restored the natural endpoints, including every output ID and text byte. The 1,824 instrumented generations include 1,536 main masks. A separate ASan/UBSan build of the diagnostic repeated the first six pairs (228 generations) with identical saved vectors, answers and K and M scores. It used the same release inference libraries.

### Disruption, restoration and misassignment

[K at 09:08](turns.jsonl#L1467) and [K at 09:47](turns.jsonl#L54) have different correct replies. Keep the original low prompt and exchange only the row at 77. The reply becomes “Bus K leaves at 09:47.” Restoring that row brings back “Bus K leaves at 09:08.” Starting with the high prompt and transplanting the low row reverses the result. In [all 32 combinations](cubes.jsonl#L1), the source of that one row determines the entire reply. The [unchanged M answer](cubes.jsonl#L2) is identical across all masks.

Now list M first in the timetable, hold it at 11:31 and change K from 11:12 to 11:53. The same two minute vectors give:

| Question | Minute row from 11:12 | Minute row from 11:53 | Other four rows |
|---|---|---|---|
| [K’s time](cubes.jsonl#L37) | Bus K leaves at 11:12. | Bus K leaves at 11:53. | All 16 assignments give the same result per column |
| [M’s time](cubes.jsonl#L38) | Bus M leaves at 11:12. | Bus M leaves at 11:53. | Same |
| [Which leaves first?](cubes.jsonl#L39) | M leaves first at 11:12. | M leaves first at 11:53. | Same |

The model copied the changed minute into all three answers. M's actual time stayed at 11:31. The bus choice stayed M. The full natural answers on the second and third lines were wrong at both endpoints. These cases locate a separation between copying a value and attaching it to the right subject. They do not locate a particular attention head responsible for the attachment.

### What can the five vectors tell us about the bus?

In a post-collection comparison, exchange the two bus labels in the timetable above while keeping their clock positions fixed. The prompts differ only at positions 71 and 79. The second minute is at 84. Even the earliest of its five affected rows begins reading at 80, so **none of the five rows can see either label** at this boundary. All five low vectors and all five high vectors are byte-identical across the exchange. This argument applies to the second clause. For the first clause some later rows can see the next bus label.

The [M question with M second](cubes.jsonl#L32) and [the same question with M first](cubes.jsonl#L38) produced identical continuation IDs and bytes on **32/32 masks**. Both natural endpoints were correct with M second and both were wrong with M first. In contrast, the corresponding [K](cubes.jsonl#L31) [questions](cubes.jsonl#L37) agreed on **0/32**. Thus information elsewhere in the prompt can change how the same five vectors affect an answer. The first attention block is the earliest point where one position could combine the second minute with its explicit bus label. The experiment leaves the actual point of combination open.

The [reader](audit.py) checks this label exchange on both panels and all six questions. For K time, M time, first bus, last bus, first destination and last destination, the numbers of identical continuations out of 32 were `0, 30, 0, 32, 31, 32` at 09 and `0, 32, 0, 27, 31, 32` at 11. Across all 384 comparisons the pair of first-position scores for K and M always changed.

### All 48 tests

“Both”, “one” and “neither” refer to supported natural endpoints. “Same” means identical endpoint continuations. “Controlled by row 0” requires two distinct endpoints and exact tracking of that row throughout all 32 masks. “Other” counts masks producing a token sequence absent from both endpoints, including repeated occurrences.

| Task, eight pairs each | Both | One | Neither | Same | Controlled by row 0 | Other /256 |
|---|---:|---:|---:|---:|---:|---:|
| Report changed bus time | 6 | 0 | 2 | 2 | 6 | 0 |
| Report fixed bus time | 6 | 0 | 2 | 6 | 1 | 16 |
| First bus | 0 | 5 | 3 | 2 | 4 | 17 |
| Last bus | 0 | 8 | 0 | 8 | 0 | 7 |
| First destination | 0 | 8 | 0 | 8 | 0 | 4 |
| Last destination | 0 | 8 | 0 | 8 | 0 | 0 |

The primary test passed **3/3 eligible pairs in each panel**. The two excluded [09](cubes.jsonl#L20) and [11](cubes.jsonl#L44) cases both asked about M when M appeared first on the timetable. The model reported K’s middle time throughout. None of the 32 comparison or destination pairs had two correct, distinct answers. There is no eligible comparison success to transfer here.

Each position has 16 pairs of masks differing at that position alone. The counts below are changes in the **entire continuation** out of 128 such pairs per column and task.

| Task | `t` | `t+1` | `t+2` | `t+3` | `t+4` |
|---|---:|---:|---:|---:|---:|
| Changed bus time | 96 | 0 | 0 | 0 | 0 |
| Fixed bus time | 32 | 2 | 2 | 2 | 2 |
| First bus | 104 | 13 | 7 | 11 | 11 |
| Last bus | 7 | 7 | 7 | 7 | 7 |
| First destination | 4 | 4 | 4 | 4 | 4 |
| Last destination | 0 | 0 | 0 | 0 | 0 |

Of 14 pairs with distinct natural replies, 12 needed only row 0 to reproduce the other complete reply in both directions. [One first-bus pair](cubes.jsonl#L45) needed row 0 plus any one other row. [One M-time pair](cubes.jsonl#L14) needed all five for the exact wording: “Bus M leaves…” versus “M leaves…”. The minute alone still followed row 0. Of the 34 pairs with identical endpoints, 27 stayed identical on every mixture. The remaining seven show why checking endpoints alone can miss an effect.

For first and last bus, the K-minus-M margin changed on **1,280/1,280** single-row comparisons. The winning token changed on **21**, all in [one test](cubes.jsonl#L45). Its masks 4, 8, 16, 20 and 30 chose K; both natural prompts chose M. The other 15 tests kept the winner unchanged. A score being sensitive to a position says little about whether the chosen bus tracks the correct relation.

## Study 22: physical Motorola

The [handset protocol](HANDSET.md) repeated 32 complete prompts over both HTTP routes with exact ranked passages. The [diagnostic server](fixed.c) bypassed the encoder. All 32 JSON/stream pairs agreed on answer, prompt and output IDs, EOG, passage IDs, and the saved V3 snapshot. Every stream reconstructed its terminal result. All 32 also matched the M4 by text, generated IDs and session bytes. That includes eight wrong replies. The subset had four setups with K listed first throughout; it does not cover all study 19 conditions.

| Client measurement, ms | Minimum | Median | Maximum |
|---|---:|---:|---:|
| First parsed stream text | 521.980333 | 538.859500 | 555.203000 |
| Complete stream | 637.708458 | 668.947792 | 720.753250 |
| Complete JSON | 640.855375 | 669.521729 | 720.534084 |
| Outside native, stream | 1.510933 | 2.6589075 | 3.494494 |
| Outside native, JSON | 2.489042 | 3.105792 | 5.465199 |

Each server was fresh with an established connection and a ticket obtained before the timed POST. “Outside native” subtracts the same request's native interval before summarizing. It includes framing, forwarding, scheduling and parsing. Stream writes are inside native time. First text preceded paired JSON completion on all 32; the median paired difference was 135.3796875 ms. [Measurements by request](device.json). Timing precision here reflects the stored readings; these are descriptive observations on one phone.

The phone also repeated the first six intervention tests. All six pairs of saved five-row spans matched the M4 byte for byte. **192/192** main masks gave the same generated IDs through EOG and text. On **188/192** both recorded first-position scores K and M were equal across devices. The exceptions were K time mask 23, first destination masks 3 and 15, and last destination mask 29. The score measurements cover just these two candidates across devices. The source of the four differences remains open.

Median instrumented replay to EOG across the 192 masks was 657.782616 ms on the phone. The 1,536 M4 masks had a median of 253.931 ms. These interval sets differ in composition and host load. They include model state reset, prompt decoding, inspection, exchange and generation. There is no HTTP or session in an intervention. The M4 wall intervals including process startup and capture were 558.690225 s for all 48 tests and 61.201651583 s for the six sanitizer tests.

The fresh API 33 arm64 binaries and checkpoint ran under shell UID 2000 on CPUs 6–7. Cleanup verified removal of the private directory, 208 files, owner marker and temporary forward. The before/after temporary directory listing digest, forwards, queried settings, services and CPU governors matched. [Study 23](COOPERATION.md) used a separate deployment.
