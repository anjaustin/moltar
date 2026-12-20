# Nine cells: which states can a frame select or identify?

## What can one boot reach?

### Takeaway

With slots 4, 5 and 6, blank reaches **16 fields, four current Boolean functions and eight observable behaviors**. Across all boots there are 72 behaviors. One isolated pulse at site 6 before framing doubles the reachable functions to eight, the maximum. [Enumeration](reachability.py#L200-L246)

### Cited Findings

Replay from the repository root, offline with standard-library Python. The second command uses only the [script](reachability.py); all schedules, boot inputs and probe words are embedded.

```sh
python3 -B -I -S 'research_notes/Computing with cellular routing/reachability.py'
python3 -B -I -S 'research_notes/Computing with cellular routing/reachability.py' --scalar-only
```

- **Interface.** Start settled, with only nine switches, bit `x+3y` from the southwest. Each 12-tick frame injects at sites 1 (tick 0 if A else 4), 3 (1 if B else the selected slot), 0 (2 and 6), 2 (7), 6 (9). Inject, sample, then update synchronously. The only answer is pulse presence at site 8 at tick 6. All pulses drain by frame end. No other observations, reloads or interleaved isolated pulses. [Specification](../../research/ca_routing/README.md#the-nine-cell-experiment) · [Engine](../../research/ca_routing/fabric.py#L112-L161)
- **Letters.** In order `AB = 00,10,01,11`, slots 5, 4, 6 give `0123`, `E123`, `DF23` respectively. Use the allowed slot for each digit. The 12 parameter choices yield eight distinct schedules and seven distinct (answer, successor) maps. Digits preserve the field; `D` and `F` have identical transitions but read different bits. Every answer is bit `A+2B` of the **pre-frame** truth table. A separate coordinate simulation agreed with `fabric.py` on all 6,144 cases. [Schedules and checks](reachability.py#L11-L77)
- **Complete component census.** Each triple is (fields, current truth tables, behavior classes); the multiplier counts closed strongly connected components. The last column gives component counts before and after merging behaviorally equivalent fields. [BFS and counts](reachability.py#L200-L226)

| Slots | From blank | Physical components, by triple | Physical / behavioral totals |
|---|---|---|---:|
| 5 | (1,1,1) | 512×(1,1,1) | 512 / 16 |
| 4 | (4,4,4) | 296×(1,1,1), 12×(2,1,1), 16×(4,2,2), 32×(4,4,4) | 356 / 23 |
| 4,5,6 | (16,4,8) | 244×(1,1,1), 22×(2,1,1), 24×(4,2,2), 16×(4,4,4), 3×(16,4,8), 1×(16,8,8) | 310 / 29 |

- Mixed-slot 16-field components have least words **0, 15, 64, 79**. Their table sets are `{0,4,8,12}`, `{0,2,8,10}`, `{1,3,6,7,8,9,12,14}`, `{0,2,8,10}` respectively. Boot 43 stays in its four-mode component. With isolated, separately drained pulses at sites `0,1,2,3,6` before framing, blank reaches all 512 fields in at most 12 pulses. Worst shortest preload to a representative of each behavior: **5, 7, 7** pulses by table row; to each behavioral component: **5, 5, 5**. [Preloads](reachability.py#L90-L105) · [Census](reachability.py#L200-L226)

### Inferences

- Only switches 4, 5, 7, 8 ever change at frame boundaries. Flipping switch 8 preserves the answer and commutes with every transition: either departure exits. Thus any boot has at most `2⁴` reachable fields and `2³` observable classes. Both bounds are attained. The field selects a table, but the frames cannot address all 512 fields from one boot. [Checks](reachability.py#L64-L77)
- Every letter permutes the fields and the classes. Finite permutations have inverses given by positive powers, so every reachable path can be reversed. All words together induce **1, 4, 1,024** distinct field permutations and **1, 4, 16** class permutations respectively. No fixed word resets even two different fields to one. [Permutation checks](reachability.py#L64-L73) · [Composition search](reachability.py#L200-L210)

### Gaps

These bounds concern settled nine-cell frames. Different sensors, arbitrary pulse injection during operation and larger rectangles require separate analysis. [Interface](../../research/ca_routing/README.md#the-nine-cell-experiment)

## How many frames identify an unknown start?

### Takeaway

For mixed slots, each distinguishable pair has some separating word of at most **three** frames. Identifying an arbitrary starting class takes **nine** frames worst-case with feedback, **11** with one fixed word, or **18** with one fixed word restoring every initial field. [Exact searches](reachability.py#L108-L197)

### Cited Findings

Starting from one block, refine by each letter's answer and successor block until unchanged. Round `k` captures every experiment of at most `k` frames. The refinement counts reproduce the local baseline; the identification lengths below are separate minima over all initial classes. Read words left to right. [Baseline](../../research/ca_routing/test_fabric.py#L70-L100) · [Search](reachability.py#L108-L197) · [Witnesses](reachability.py#L263-L268)

| Slots | Refinement to stability | Adaptive | Fixed | Fixed, restoring all 512 |
|---|---|---:|---|---|
| 5 | 16 | 4 | 4: `0123` | 4: `0123` |
| 4 | 16→43→44 | 7 | 9: `123E123E1` | 10: `123E1E3E2E` |
| 4,5,6 | 16→62→72 | 9 | 11: `23EEF23E2F3` | 18: `23E2F23FEF3FEFFEFF` |

- **Sharp pair bound.** Fields 0 and 15 agree through every two-frame test under either alphabet containing `E`. `EE2` returns `001` versus `000`, ending at 416 versus 431. Conversely, mixed-slot `DD` takes `0 → 32 → 256` with answers `00`; 0 and 256 agree forever. Even feedback cannot synchronize those two fields: identical observations force identical choices, which preserve their difference. [Witness checks](reachability.py#L230-L240) · [Symmetry](reachability.py#L64-L69)
- **Further ambiguity.** The largest mixed-slot class contains 62 fields. Even with switch 8 fixed low, fields 2 and 5 both remain fixed and answer zero to every letter. [Counts](reachability.py#L200-L206) · [Check](reachability.py#L230-L231)
- **Portable three-bit test.** Preload `(0,0,0,2,3)` to 15. Within that component, `3F3` gives `000,001,010,011,100,101,110,111` on representatives `63,47,31,175,15,191,143,159`, respectively. Append `FFF` to restore: `F⁴` is identity. In the blank component `23D3DDD` separates all eight behaviors and restores. [Replay](reachability.py#L238-L246)

### Inferences

- **Minimality.** The adaptive search tries every letter and both answer branches on surviving successor classes; permutations preserve their correspondence to initial candidates. For fixed words, moving letters alone leave blocks of 16, 20, 21 classes tied respectively, forcing at least 4, 5, 5 stationary reads. Enumerate all shorter movement sequences within that budget. For each, test whether any selection of available stationary reads at its prefixes separates all remaining pairs. For restoration require the identity permutation and even grant every moving letter's answer free at every prefix. Failure of this more permissive search excludes all shorter restoring words. The script separately replays each witness on every field. [Proof by exhaustion](reachability.py#L132-L197)

### Gaps

The adaptive minimum allows the field to change. Adaptive identification with mandatory restoration was not measured. [Search objective](reachability.py#L132-L148)
