# Verification record: state-dependent routing

**December 19, 2026.** CPU experiments and mathematical proofs only. The [replay commands](../research/ca_routing/README.md#reproduce) are independent. Python checks use `unittest` and explicit failure conditions. Lean 4.23.0 uses `Std`, kernel reduction and induction. The [proof file](../research/ca_routing/Routing.lean) reports dependencies with `#print axioms`. The only axioms listed across its 18 results were the standard `propext`, `Classical.choice` and `Quot.sound`.

## Attempts to break the interpretation

| Claim under test | Intervention | Result |
|---|---|---|
| Repeated pulses can write every program | Inject only at the southwest corner of a blank `3×3`, letting each pulse drain | The orbit closes after 16 states and covers only 10 functions. Multiple boundary ports reach all 512 fields. |
| Order alone always changes the program | Serialize identical counts at sites 0 and 2 in different orders | Same settled state. With overlapping traffic, sites `0,0,0,0,2,0` vs `0,0,0,2,0,0` produce 41 (AND) vs 9 (XOR). Only the first merges, at site 5 at tick 5. |
| A hidden input or output selector chooses the function | Exchange only bit 5 of those two settled states | AND and XOR exchange places over the complete tables. The port and sampling time stay fixed. |
| The frozen paths suffice | Disable all switch flips while processing ordinary queries | 320 states always answer zero, 192 always answer one. No nonconstant functions remain. |
| A correct answer establishes reuse | Remove the last pulse from a `00` read of word 43 | The answer stays 0; the final word is 491. The strict checker rejects it. |
| All states advance on `00` with the early slot | Classify the period of the state transition for each initial pattern | 296 states fixed, 24 of period two, 192 of period four. These are counts of states. |
| A merger explains the changed switch field | Supply one missing visit at the merge site after the frame | Exact restoration in all 216 changed states. Merger sites 4, 5, 7, 8 occurred 128, 32, 32, 24 times. |
| States with equal truth tables are interchangeable | Refine by answer and successor class for every legal input until stable | 16 classes for ordinary reads, 44 for early-slot operation, 72 for the three-slot alphabet. |
| Reversing two timing symbols is invisible | Compare `E,D` with `D,E` for all 512 starts | 440 identical fields, 8 different fields with the same next truth table, 64 different next tables. |
| The word calculation bypasses the carry path | Toggle site 22, the first slice's north carry source in a `5×15` layout | `3+1` changes from 4 to 2. Both runs restore the exact starting field. |
| Every instruction string denotes a distinct word function | Compare `(0,ADD,0)` and `(0,XOR,0)` including carry-in | Identical on all 128 three-bit input triples. |
| The proof accepts arbitrary tap or program numbers | Substitute readout site 7 for 8; separately replace 9180 with 9181 in temporary Lean input | Lean rejected `gates` and `fullAdder` respectively. The latter failed for `A=1,B=0,C=1` among other cases. |

## Enumeration and composition

The [15 tests](../research/ca_routing/test_fabric.py) passed. They use a synchronous bit-mask simulator, an isolated pulse path oracle, count propagation, an arrival-order circuit, and ordinary integer and Boolean operations.

* Breadth-first search from blank reached 512/512 `3×3` fields and 32,768/32,768 `3×5` fields. The longest shortest setup histories were 12 and 21 isolated boundary pulses. Representatives for all 16 read functions with the readout switch initially zero require at most seven. The 17 selected `3×5` representatives require at most nine.
* All `3×5` fields were classified by comparing both arrival cuts on eight input triples in parallel. Eight fields met the full-adder contract. The Boolean operations require independence from carry-in and no early vertical outputs. The synchronous checker independently exercised all 136 selected slice cases.
* All 289 adjacent instruction pairs passed for all 32 two-bit operand/carry triples (9,248 executions). Six-bit addition passed all 8,192 triples. A carry crossed every digit for all-ones plus one at widths 1, 8, 16, 17, 32 and 64. Larger widths here use the bit-mask simulator.
* The west-edge compiler passed every ordered pair of `3×2` states using both explicit walks and aggregated counts, plus every blank-to-`3×5` target using counts. For eight-bit ADD, 47,916 explicitly routed isolated pulses reached the required field from zero, then `255+1` returned 256. The corresponding 17-bit setup count was 53,674,274, evaluated by count propagation. Neither count is a minimum over all writing protocols.

## Arithmetic replay

The [offline replay](../research/ca_routing/model_replay.py) calls the [existing scalar reference](../research/aie_file_input/network_test.py) once per full-plane tick. A separate scatter implementation predicts the complete maps, including duplicate channels, unused channels, padding and exiting pulses. Only actual reference output channels 0 and 1 feed the next call. The host injects pulses, reads the specified clocks and absorbs exits. Independent rectangles share a plane with one empty row or column between them. There is no masking between word slices.

| Cases | Count | `120×90` model ticks |
|---|---:|---:|
| Every state and input pair, slot 5 | 2,048 | 48 |
| Every state and input pair, slot 4 | 2,048 | 48 |
| Every state and input pair, slot 6 | 2,048 | 48 |
| Selected `3×5` programs and input triples | 136 | 18 |
| Blank, four setup pulses, eight consecutive queries | 1 | 116 |
| Both orders of two timing symbols, then identical read | 2 | 36 |
| Eight-bit programs, operands 173 and 107 | 17 | 276 |
| Seventeen-bit all-ones plus one | 1 | 273 |

All **894,758,400** modeled map bytes matched across 863 ticks. The continuous stream `(10,00)` repeated four times returned `0,0,0,1,1,1,1,0` and ended at word 43. The two order tests returned `0,0,0` and `0,0,1`. The eight-bit AND, XOR, OR and ADD answers were 41, 198, 239 and 280. The seventeen-bit carry returned 131,072. Except for the explicitly blank streams, this replay initializes the supplied fields directly. The separate setup tests check their reachability.

| SHA-256 | Object |
|---|---|
| `cd4406b7b93802613426efe2dc673527e42e38c995fec525a2de066f0b1a7e2f` | Existing `network_test.py` |
| `c9a5f35dbebc55ad1b52d4dc0b86160841bda5d8275adbeaa2ab018a03f4b006` | Logical coefficients |
| `285e7b6dd606a305394db2476292bff803bf22ae32cb7d2d5f3a3c723b9d186d` | Packed coefficients accepted by `encode` |
| `4175644e342967e16848243bb619c6a1ca2e7f4c92df9f3d77922f3c1548c732` | All model maps in replay order, loops 64, 65, 66 per tick |

The original 21 AIE regression tests also passed offline with the retained chart, NumPy and matched vendor library. The earlier device captures concern other weights and inputs. CPU agreement cannot attest to an AIE submission, a specific hardware latency or autonomous feedback.
