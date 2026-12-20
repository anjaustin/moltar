# Independent check of identification and restoration on nine cells

## Why must a fixed mixed probe restoring every field take 18 frames?

### Takeaway

**18 is exact.** `H = 23E2F23FEF3FEFFEFF` gives 72 distinct transcripts, with exactly the reference classes as fibers, and returns all 512 fields. A separate lower bound needs only 21 of the classes for the observation test. [Witness](identification_check.py#L90-L102) · [Certificate](identification_check.py#L105-L149)

### Cited Findings

Replay from the repository root (tested with Python 3.9.6). The [checker](identification_check.py) uses the unmodified [engine](../../research/ca_routing/fabric.py#L112-L161); it neither imports nor runs `reachability.py`.

```sh
python3 -B -I -S 'research_notes/Computing with cellular routing/identification_check.py'
```

- Each settled 12-tick frame returns only the pulse bit at site 8, tick 6, before update. For `AB = 00,10,01,11`, slots 4, 5, 6 give `E123`, `0123`, `DF23`. The 12 choices give eight schedules and seven distinct answer/transition maps. Digits preserve the field. `E,D,F` read old table bits `0,0,1`; `D,F` have the same transition. Every transition permutes both fields and classes. [Interface](../../research/ca_routing/README.md#the-nine-cell-experiment) · [All cases](identification_check.py#L22-L69)
- The [21 representatives K](identification_check.py#L18-L21) have distinct classes. Every letter permutes those classes among themselves. On them **all letters except `2,3` always answer zero**. Thus any fixed identifier needs at least five `2,3` reads, since four bits give at most 16 codes. [Closure check](identification_check.py#L105-L110)

### Inferences

1. Delete digits and write `D` for either slot-6 move. A word of length ≤17 has at most 12 moves. `E` cycles `(4,52,420,148)` while `D` fixes all four; `D` cycles `(13,45,269,301)` while `E` fixes all four. Raw return forces **each** move count divisible by four. [Cycle checks](identification_check.py#L127-L131)
2. Keep one cyclic rotation per move string. If `uv` restores and identifies, starting `vu` at the image under `u` gives the rotated transcript and restores that image. These images range over all fields and permute classes. Cutting the full word before any desired move realizes the corresponding rotation, including interleaved reads. [Permutation checks](identification_check.py#L41-L69)
3. Enumerate binary move strings subject to those counts and rotations; require exact return on all 512. At lengths `0,4,8,12`, respectively **1,2,4,14** strings survive. Grant both reads at every prefix, including the ends. The maximum numbers of distinct rows on K are **4,12,17,21**. Just three strings give 21. [Enumeration](identification_check.py#L127-L149)
4. A read column lists one prefix's `2` or `3` answers across K. Repeating a column adds nothing; adding distinct columns cannot merge rows. For `DDEDDEDDEDDE`, `DDDDEDDEEDDE`, `DDDDEDDDDEEE` there are respectively **16,14,12** distinct columns. Among all five-column subsets the maximum is **20 rows in each case**. Thus even granting arbitrary read placement, 12 moves require ≥6 reads. This excludes every length ≤17. [Column counts](identification_check.py#L113-L149)

### Gaps

The rotation argument requires one fixed restoring word. Adaptive restoration was not optimized. [Scope of original claims](reachability.md#L59-L65)

## Which other minima and reachability claims hold?

### Takeaway

All reported minima below pass. Each concerns identifying the **initial behavior** across all starts. Only the last column requires raw restoration. [Checks and witnesses](identification_check.py#L270-L300)

### Cited Findings

| Slots | Classes through depths 1,2,3 | Blank: fields/tables/classes | Adaptive worst case | Fixed | Fixed restoring |
|---|---|---|---:|---|---|
| 5 | 16,16,16 | 1/1/1 | 4 | 4 `0123` | 4 `0123` |
| 4 | 16,43,44 | 4/4/4 | 7 | 9 `123E123E1` | 10 `123E1E3E2E` |
| 4,5,6 | 16,62,72 | 16/4/8 | 9 | 11 `23EEF23E2F3` | 18 `H` |

- The checker groups starts by all possible last bits through depth three, then verifies identical answers and successor labels within every class. Induction gives agreement forever. Fields 0 and 15 agree through depth two; `EE2` gives `001` versus `000`. Three frames suffice for a **known pair**, while one three-bit transcript labels at most eight possibilities. [Reference and orbit](identification_check.py#L51-L79) · [Pair](identification_check.py#L287-L292)
- From blank the mixed tables are `{0,4,8,12}`. Only switches `4,5,7,8` ever change at boundaries; flipping bit 8 commutes with all moves and preserves answers. This bounds any one boot by 16 fields and eight behaviors. Separate preparation is outside interrogation. [Invariants](identification_check.py#L35-L48) · [Preparation](../../research/ca_routing/test_fabric.py#L102-L111)

### Inferences

- **Adaptive:** build layers tracking surviving initial labels and the prefix permutation. Keep every letter, including non-splitting moves, unless a branch exceeds the remaining binary leaf capacity. Work backwards: some letter must win on both possible branches; empty and singleton sets are finished. Mixed depth 8 has unresolved layer sizes `1,14,120,710,2498,5176,5484,2332,0` and a losing root. Depth 9 wins. All winning trees replay on 512 starts. [Algorithm](identification_check.py#L184-L236)
- **Fixed mixed:** even full tables at every prefix of four moves give ≤71 classes. Ten frames therefore require five moves and five `2,3` reads. Of 32 move strings, six pass the full-table test. Only `EDEDE` with reads `2,23,3,3` after respectively `0,2,4,5` moves separates K. The four `D/F` assignments give **53,63,65,71** codes. [Exhaustion](identification_check.py#L157-L181)
- **Slot 4:** one move permits ≤43 classes. On [20 closed classes](identification_check.py#L19-L21), `E` always answers zero. Five reads across all four phases give ≤18 codes; six across the first three give ≤19. Thus at least nine frames, or ten with a positive multiple of four moves. Slot 5 needs four bits for 16 tables. [Checks](identification_check.py#L152-L156)
- I found no unsound pruning in the [original search](reachability.py#L132-L197). Permutations preserve candidate identities; stationary reads can be placed at their prefixes. The restoring relaxation grants all move outputs there, so merging `D,F` cannot remove a solution. [Independent exclusions](identification_check.py#L127-L236)

### Gaps

These tests assume settled frames, one bit per frame, no resets or loader pulses during interrogation, and the stated deterministic model. [Contract](../../research/ca_routing/README.md#which-patterns-count-as-different-states)

## Can a transcript-only decoder predict, confirm and undo?

### Takeaway

**Yes.** All 512 starts × 12 nominal challenges passed, including raw return checked separately by the simulator. [Trial code](identification_check.py#L239-L267)

### Cited Findings

- The [13- and 34-frame constructions](observability.md#L48-L58) produced exactly 44 and 72 codes respectively, matching reference partitions in both directions and returning every field. Both are upper bounds. `H` without its last `FF` still gives 72 codes and returns every class, but only **448/512** fields. Thus 16 is a verified upper bound for class-only restoration. [Replay](identification_check.py#L280-L300)
- Offline, name classes by their least representative and tabulate `transcript → class` and `(class, letter) → (answer, next class)`. Online, decode `H`, commit both predictions before sending the challenge, compare its answer and decode another `H` to confirm the destination. Undo moves by three more copies; digits require none. Only the fixture sees `Result.state`. [Decoder](identification_check.py#L239-L267) · [Fourth powers](identification_check.py#L44-L48)

### Inferences

The class predicts every legal continuation. Its representative need not be the actual field: `DD` takes 0 to 256 with `00` and restores every class; even 2 and 5 both stay fixed and always answer zero. A repeated code alone cannot certify raw return. [Counterexamples](identification_check.py#L287-L292)

### Gaps

No device or unknown implementation was tested. The decoder uses a known model; the class-only restoring minimum remains unchecked. [Experimental limits](observability.md#L83-L88)
