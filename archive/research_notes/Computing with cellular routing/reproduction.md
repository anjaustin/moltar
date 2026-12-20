# Computing with cellular routing: local reproduction and evidence audit

## 1. What does the nine-cell machine demonstrably compute and remember?

### Takeaway

The strongest example is a fixed input protocol under which a nine-cell grid returns the current Boolean answer and `00` selects the next operation. Lean proves the complete answer stream and final field for **every finite input list from four specified states**. The figures **512, 16, 44 and 72** describe different things: physical settled fields and three partitions of those fields by observable future answers. [Stream theorem](../../research/ca_routing/Routing.lean#L105-L196) · [Observer and counts](../../research/ca_routing/test_fabric.py#L70-L111)

### Cited Findings

#### Reproduction record, December 19, 2026

I ran the three commands below from the repository root, off-device, with the original files. The working tree was on `main` at `df32ecac89ecb0a708563b8a15cbed223626b46b`; the routing, `ca_program_*` and AIE files were untracked, so that commit alone cannot reproduce the inputs. See the [file hashes below](#source-digests). Host: arm64 macOS 26.7.3, `/Library/Developer/CommandLineTools/usr/bin/python3` 3.9.6, optimization off. I set `PYTHONDONTWRITEBYTECODE=1` to avoid writing caches. Lean reported `4.23.0`, `arm64-apple-darwin23.6.0`, commit `50aaf682e9b74ab92880292a25c68baa1cc81c87`, Release. The commands assume that version of `lean` is on `PATH`.

```sh
export PYTHONDONTWRITEBYTECODE=1
python3 -S research/ca_routing/test_fabric.py -v
lean research/ca_routing/Routing.lean
python3 -S research/ca_routing/model_replay.py
```

- **All three succeeded.** Python: `Ran 15 tests in 2.135s`, `OK`, eight gate tests and seven slice tests, no skips. Lean checked all 18 named results. Full scalar replay: `Verified 863 ticks, 894758400 model bytes; SHA-256 4175644e342967e16848243bb619c6a1ca2e7f4c92df9f3d77922f3c1548c732`. This matches the earlier record. [Tests](../../research/ca_routing/test_fabric.py#L92-L286) · [Lean result list](../../research/ca_routing/Routing.lean#L288-L305) · [Replay driver](../../research/ca_routing/model_replay.py#L118-L157) · [Earlier record](../../journal/ca_program_turbo.md#L22-L55)
- **Exact Lean output by dependency set:** none for `coefficients`, `carryLaw`; `propext` alone for `gates`, `change`, `coldStart`, `allStates`, `fourthPower`, `orderMemory`, `boot`, `oneFrame`, `streams`, `twoVisits`, `operations`, `fullAdder`; `propext, Classical.choice, Quot.sound` for `splitVisits`, `rowLaw`, `compareCuts`; `propext, Quot.sound` for `addition`. No `sorryAx` in the original run. The file imports `Std`; the finite grid and tile evaluations use `decide +kernel`, while proofs including `streams` and `addition` use induction. [Proof source and `#print axioms`](../../research/ca_routing/Routing.lean#L1-L307)
- **Expected negative results:** I piped two separate substitutions of the original source through the same compiler with `--stdin`, leaving files untouched. Replacing `mid.2.testBit 8` with `mid.2.testBit 7` exited 1: `gates` failed at line 93, also `change`, `allStates`, `orderMemory` and cases of `oneFrame`. Replacing both `tile 9180` occurrences with `tile 9181` exited 1: `fullAdder` failed at line 264 for `(A,B,C)=(1,0,1)` and `(1,1,1)`. These reproduce the deliberate failures in the journal. [Readout](../../research/ca_routing/Routing.lean#L71-L103) · [ADD](../../research/ca_routing/Routing.lean#L256-L264) · [Journal controls](../../journal/ca_program_turbo.md#L18-L20)

#### Fixed rule and protocol

- A site holds a pulse `p` and switch `b`. An occupied site sends a pulse east when its old switch is 1, north when 0, then flips the switch. `b′=b XOR p`; `p′=(p_west AND b_west) OR (p_south AND NOT b_south)`. Two simultaneous arrivals coalesce. Edges absorb exits. Index `x+width*y` starts southwest. Each update increases a moving pulse's `x+y` by one, so a `w×h` field drains within `w+h−1` updates after the last injection; idle switches then hold. [Rule and boundaries](../../research/ca_routing/fabric.py#L31-L39) · [Synchronous step](../../research/ca_routing/fabric.py#L112-L148) · [Drain bound](../../research/ca_routing/README.md#L117-L121)
- A 12-tick frame sends six pulses. Site 1 gets `A` at tick 0 if true, 4 otherwise; site 3 gets `B` at 1 if true, `late_b` otherwise. Site 0 gets ticks 2 and 6, site 2 gets 7, site 6 gets 9. Sample the pulse at **site 8, tick 6**, with bit position `A+2B` in a truth table. Python injects, samples, updates. Lean reads after six updates, before the tick-6 injection; that injection cannot touch site 8. Python rejects occupied injections and incomplete frames. `query` also rejects mergers, third or missing visits and any unrestored bit; `run` permits deliberate state changes. [Schedule](../../research/ca_routing/fabric.py#L103-L161) · [Lean clock and frame](../../research/ca_routing/Routing.lean#L63-L80)
- **Why phase matters:** `λ=t−x−y` is invariant along a path. Distinct labels prevent coincidences. One arrival on every incoming boundary edge gives every site two separate visits by induction over `x+y`: each predecessor sends one pulse each way. The site flips twice. The earlier label goes east for initial 1 and north for 0. Slot 5 supplies labels `−1` or `3` for A, `0` or `4` for B, and `2,6,5,7` for the other pulses. Only marker 2 can reach site 8 at tick 6. Slot 4 gives both false data pulses label 3, permitting a collision after the marker **in label order**. This argument justifies the isolated-walk oracle; it is written mathematics outside Lean's grid evaluation. [Phase argument](../../journal/ca_program_reflect.md#L39-L53) · [Oracle](../../research/ca_routing/test_fabric.py#L26-L34)

#### Three examples worth showing

1. **Same clock, changing function.** The isolated site sequence `0,0,0,3` takes blank through `0→73→218→483→43`; Lean's injection masks are `1,1,1,8`, five ticks each. With slot 4, each `00` advances the cycle below. `10`, `01`, `11` preserve the word. In these four states `00` merges at **site 4, tick 5**; the answer sampled at tick 6 still belongs to the old function. “Return the old answer, then advance” describes the logical contract; physical changes can precede sampling. [Boot and transition proof](../../research/ca_routing/Routing.lean#L107-L175) · [Table](../../research/ca_routing/README.md#L68-L77) · [Execution](../../research/ca_routing/fabric.py#L41-L59)

   | Old word | Function (truth-table integer) | Answers `00,10,01,11` | Word after `00` |
   |---:|---|---|---:|
   | 43 | AND (8) | 0,0,0,1 | 283 |
   | 283 | NOR (1) | 1,0,0,0 | 139 |
   | 139 | NAND (7) | 1,1,1,0 | 187 |
   | 187 | OR (14) | 0,1,1,1 | 43 |

   The continuous CPU case starts blank, sends 4 setup plus 48 frame pulses over `20+8×12=116` ticks, and queries `(10,00)` four times. I obtained `0,0,0,1,1,1,1,0` (low bit first, packed 120), final word 43, no pulse. **Blank already computes AND** under balanced reads. Four setup pulses select the specified cycle: starting at 0, successive slot-4 `00`s instead visit `0→48→416→144→0`. [Stream constructor and check](../../research/ca_routing/model_replay.py#L98-L108) · [Blank AND and trigger test](../../research/ca_routing/test_fabric.py#L92-L100) · [Trigger](../../research/ca_routing/Routing.lean#L146-L158)

2. **Remember order after identical visible answers.** Let `E` mean `00` with slot 4 and `D` mean `00` with slot 6. From zero, `E,D` gives `0→48→48`, and `D,E` gives `0→32→272`. Each prefix answers `0,0`. A common balanced `01` read then returns **0 vs 1**; the settled truth-table integers are 0 and 4. The two histories have the same multiset of timed frames. `orderMemory` proves both settled outcomes and the distinguishing read; the two prefix answers are additionally checked in the 36-tick CPU cases. [Lean](../../research/ca_routing/Routing.lean#L160-L168) · [Python](../../research/ca_routing/test_fabric.py#L164-L178) · [Replay](../../research/ca_routing/model_replay.py#L111-L115) · [Expected answers](../../research/ca_routing/model_replay.py#L143-L146)
3. **One retained bit exchanges two functions.** Six consecutive site injections `0,0,0,0,2,0` vs `0,0,0,2,0,0`, followed by four empty ticks, leave 41 (AND) vs 9 (XOR). The first merges at site 5, tick 5. `41 XOR 9=32`; exchanging just bit 5 exchanges the whole truth table. Fully draining each pulse before the next gives **9 in both orders** in my rerun. The change theorem checks the two final fields and complete read tables; Python checks the merger and serialization. [Lean `change`](../../research/ca_routing/Routing.lean#L95-L103) · [Transplant control](../../research/ca_routing/test_fabric.py#L119-L130)

#### Eight gate tests: what each pass covers

| `GateTests.test_…` | Scope and result |
|---|---|
| [all_states_and_all_queries](../../research/ca_routing/test_fabric.py#L102-L111) | Isolated boundary-pulse BFS reaches all 512 settled words from zero; maximum shortest distance 12. All 16 functions occur with bit 8 initially zero, with worst minimum setup 7. All `512×4` slot-5 queries agree with the walk oracle and pass strict restoration. |
| [single_port_limit](../../research/ca_routing/test_fabric.py#L113-L117) | Isolated pulses at the southwest site alone return to zero after 16 distinct fields, covering 10 functions. |
| [order_and_state_transplant](../../research/ca_routing/test_fabric.py#L119-L130) | The 41/9 case above, both complete truth tables, bit swap and serialization. |
| [controlled_merger](../../research/ca_routing/test_fabric.py#L132-L162) | All slot-4 answers agree with the oracle; only `00` can change state. The `00` map has 512 targets. Period 1/2/4 counts are **296/24/192 states**, respectively. The 216 changes have one merger each: sites 4/5/7/8 occur 128/32/32/24 times. One isolated walk from the missing visit's site restores every changed field; this diagnostic permits interior injection. |
| [order_memory_from_zero](../../research/ca_routing/test_fabric.py#L164-L178) | Compares both orders for all 512 starts: 440 identical fields, 8 different fields with equal next tables, 64 different next tables. Checks all slot-6 answers against the oracle. |
| [distinguishable_states](../../research/ca_routing/test_fabric.py#L70-L100) | Fixed-point partitions below. Example: words 0 and 4 both give AND; after `D`, a common `11` read returns 0 vs 1. |
| [all_four_mode_streams_of_length_eight](../../research/ca_routing/test_fabric.py#L180-L194) | From the boot state, checks all four outgoing edges per distinct `(field, expected phase)` at each of eight depths, covering every length-eight prefix by merging identical continuations. The proof for arbitrary finite streams is separate. |
| [freeze_omission_and_wrong_phase](../../research/ca_routing/test_fabric.py#L196-L208) | Freezing flips leaves 320 constant-zero and 192 constant-one tables. Omitting the tick-9 pulse in a `00` read of 43 preserves answer 0 but ends at 491. Strict checks reject that read, a slot-4 merger on 43, and an occupied injection. |

Lean `gates` evaluates 16 representatives × 4 inputs; `coldStart` checks explicit legal seeds and final fields. `allStates` evaluates all 512 × 4 starts/inputs for slot-5 restoration, equality of slot-4 and slot-5 answers, complete drain and slot-4 preservation on non-`00`. `fourthPower` checks four triggers restore every settled start. `oneFrame` checks 4 × 4 transitions; `streams` uses those identities in list induction, including both final switch and pulse masks. The BFS distances, merger counts and minimization are Python findings. [Lean representatives](../../research/ca_routing/Routing.lean#L82-L93) · [Finite checks and induction](../../research/ca_routing/Routing.lean#L132-L196)

#### Observer audit

Starting with one class, refine each state by the ordered tuple `(answer, previous class of successor)` over allowed inputs. Depth `k` captures distinction by some sequence of at most `k` frames, by induction on the first input and suffix. Canonical labels allow equality of the **whole partition** to detect stabilization. The observer sees one answer per frame. It never sees the state number, the merger log or any other channel. [Algorithm](../../research/ca_routing/test_fabric.py#L70-L89) · [Observer contract](../../research/ca_routing/README.md#L81-L91)

| Legal slots | Distinct physical input schedules | Classes after 1 / 2 / 3 frames | Stable over all 512 | Reachable from blank using only these frames: fields / classes |
|---|---:|---:|---:|---:|
| 5 | 4 | 16 / 16 / 16 | 16 | 1 / 1 |
| 4 | 4 | 16 / 43 / 44 | 44 | 4 / 4 |
| 4, 5, 6 | 8 | 16 / 62 / 72 | 72 | 16 / 8 |

The last column and following distinctions are supplementary recounts from the same [gate transitions](../../research/ca_routing/fabric.py#L151-L161) and [refinement](../../research/ca_routing/test_fabric.py#L70-L100). I removed duplicate schedules (`B=1` ignores `late_b`), retained the final labels, and closed `{0}` under the supplied frame successors until unchanged. From word 43 the combined alphabet reaches just four fields in four classes. Arbitrary isolated setup pulses are a different input protocol. [Setup search](../../research/ca_routing/test_fabric.py#L11-L23)

- Of the **216** field changes under `E`, **192 change the current truth table**. The remaining 24 merge at site 8, e.g. `65→321`, both OR. They are observationally equivalent indefinitely: switching bit 8 only changes which open edge an already sampled pulse exits. I checked equal final class for every `s` and `s XOR 256`. The 8 equal-table/different-field order pairs above also remain equivalent with all three slots. The 72 pairs with different fields in the order test and the 72 global classes count different objects. [Exit masks](../../research/ca_routing/fabric.py#L35-L39) · [Merger and order checks](../../research/ca_routing/test_fabric.py#L132-L178)
- Slot 6 can write on **both `00` and `10`**: I counted 96 changed starts for each, 64 with changed tables and 32 mergers at site 8. Here the false-B pulse has label 5, shared with the tick-7 injection at site 2. The “only `00` advances” statement requires slot 4. [Schedule](../../research/ca_routing/fabric.py#L151-L161) · [Slot-4 contract](../../research/ca_routing/Routing.lean#L146-L158)

For reproduction of the additional counts, run this in `research/ca_routing` with `python3 -S`, using the [original frame, oracle and partition definitions](../../research/ca_routing/test_fabric.py#L26-L89):

```python
from fabric import gate
from test_fabric import table
S = range(512)
for slots in [(5,), (4,), (4,5,6)]:
    F = list(dict.fromkeys(gate(i % 2, i // 2, late_b=t) for t in slots for i in range(4)))
    R = [[f.run(s) for f in F] for s in S]
    L = [0]*512
    while True:
        d = {}
        K = [tuple((r.answer, L[r.state]) for r in row) for row in R]
        V = [d.setdefault(k, len(d)) for k in K]
        if V == L: break
        L = V
    for start in [0,43]:
        A = {start}
        while True:
            B = A | {r.state for s in A for r in R[s]}
            if A == B: break
            A = B
        print(slots, len(F), len(d), start, len(A), len({L[s] for s in A}))
assert all(L[s] == L[s ^ 256] for s in S)
E, D, T = (gate(a,0,late_b=t) for a,t in [(0,4),(0,6),(1,6)])
for f in [E,D,T]:
    pairs = [(s,f.run(s).state) for s in S]
    print([sum(g(x) != g(y) for x,y in pairs) for g in (int,table,L.__getitem__)])
xy = [(D.run(E.run(s).state).state, E.run(D.run(s).state).state) for s in S]
print([sum(g(x) != g(y) for x,y in xy) for g in (int,table,L.__getitem__)])
```

### Inferences

- The four-mode controller remembers a count of `00` modulo four. The order example uses an extra timing choice and a different initial state. It supports sensitivity to order under controlled collisions; a claim that every reordering changes behavior would fail the serialization control. [Modes](../../research/ca_routing/Routing.lean#L105-L132) · [Order experiments](../../research/ca_routing/test_fabric.py#L119-L178)
- Which future behavior matters depends on the available inputs and outputs. Reading full maps, observing the destination of exits, conditioning the decoder on the program, or leaking the merger log would change the experiment. Keeping the observer fixed is essential to interpreting the class counts. [Experimental brief](../../journal/ca_program_raw.md#L5-L9) · [Single sample and diagnostic return](../../research/ca_routing/fabric.py#L95-L148)

### Gaps

The proof does not address arbitrary phase errors or unscheduled injections. The initial brief asks for an idle-frame test; the 15 named tests contain no standalone zero-input frame test. Quiescence follows directly from the rule. There is no performance criterion, training rule or held-out improvement evidence for learning. [Brief](../../journal/ca_program_raw.md#L9) · [Test suite](../../research/ca_routing/test_fabric.py#L92-L286) · [Limits](../../journal/ca_program_synth.md#L11-L13)

## 2. What supports programming, carry propagation and addition at larger widths?

### Takeaway

Lean proves a row count law, the individual comparator and tile contracts, and arbitrary finite **abstract** ripple addition. The mathematical link to the timed rectangle is the placement and label induction in the journal. A connected word read restores its program; the changing-operation experiment uses the separate nine-cell frame. [Lean](../../research/ca_routing/Routing.lean#L198-L286) · [Placement proof](../../journal/ca_program_reflect.md#L55-L87) · [Scope](../../research/ca_routing/README.md#L117-L121)

### Cited Findings

#### Writing a field

- `carryLaw` checks `b+p=b′+2(p AND b)`. By induction `splitVisits` gives the new bit `(v+b) mod 2` and `floor((v+b)/2)` east departures after `v` separate visits. `rowLaw` proves `V+2^w r=U+k+Σ 2^x s_x`, where `U,V` are row words, `k` west arrivals, `s_x` arrivals from below, `r` east overflow. The definitions count distinct visits, so simultaneously merged arrivals cannot simply be counted twice. [Lean arithmetic](../../research/ca_routing/Routing.lean#L21-L61)
- For known initial bits, choose `k=(target−U−Σ 2^x s_x) mod 2^w` per row from south to north. East/north motion prevents changes to completed rows. The `h` west digits in `[0,2^w)` uniquely cover all `2^(wh)` settled fields given that protocol. The row-to-grid induction, serialization and bijection are written arguments. `write_counts` computes a plan; `settle_counts` propagates counts without simulating individual ticks. [Derivation](../../journal/ca_program_reflect.md#L19-L37) · [Implementation](../../research/ca_routing/fabric.py#L61-L92)
- Under this west-only protocol the bottom row can require `2^w−1` pulses. For *all* south and west inputs but no mergers there are `d=w+h−1` distinct sites, with at most `binomial(L+d,d)` count vectors through `L` pulses. To write every field that number must reach `2^(wh)`. This counting bound does not specify a minimum for any one useful program, and the count argument no longer applies with collisions. [Bound and assumptions](../../journal/ca_program_reflect.md#L35-L37)

#### Where the proof changes level

1. `compareCuts` proves that for the pair `[λ<P,λ≤P]`, minimum acts as componentwise OR and maximum as AND. `twoVisits` proves restoration and sorting given two sequential visits. Early/marker/late are `11/01/00`. In a `3×5` slice, south inputs are `[late,C,late]`, west inputs `[A,marker,B,late,late]`. Observe marker presence at local `(2,3)`. Carry means the rightmost north departure is strictly early. [Lean cut and tile definitions](../../research/ca_routing/Routing.lean#L198-L245)
2. `operations` checks 16 listed words × 8 triples, including independence from incoming carry and **no early north departures**. `fullAdder` checks word 9180 on 8 triples, no early north on the other two columns and `sum+2·carry_out=A+B+C`. `addition` inducts on a little-endian list of pairs with arbitrary initial carry. Its empty suffix uses a zero-operand extra ADD to expose carry. `ripple` is composed from `addBit`; no general rectangular `clock` instance appears in this theorem. [Lean contracts](../../research/ca_routing/Routing.lean#L246-L286)
3. The **bridge outside Lean** places slice `i` at `(i,5i)`, fills unused sites with 1, and injects once per south and west edge. For `m` slices the true data labels are in `0..2m`, markers `P_i=3m−i` in `2m+1..3m`, default labels `3m+1+j` for boundary edge `j`. Injection tick is `λ+x+y`. Each label is distinct. Filler 1s send the earlier arrival east, preserving the required early/marker/late classes and keeping other vertical inputs late. The prior rightmost column `i+2` is exactly the next middle column. Anything strictly early there is a true data label, early even for the next marker; the current marker itself becomes late. This also explains how a logic instruction clears carry. [Proof](../../journal/ca_program_reflect.md#L69-L83) · [Layout and schedule](../../research/ca_routing/fabric.py#L164-L208)
4. `schedule` knows width, operands and initial carry. `layout` knows opcodes. `compute` directly initializes the programmed field and adds the final zero-operand slice. The host samples `(i+2,5i+3)` at tick `3m+5+5i` and assembles the low-to-high answer bits. There is no carry read, branch, crop, reinjection or arithmetic between slices. [Execution and sampling](../../research/ca_routing/fabric.py#L112-L148) · [Program and data paths](../../research/ca_routing/fabric.py#L164-L208)

#### Seven slice tests: what each pass covers

| `SliceTests.test_…` | Scope and result |
|---|---|
| [exhaustive_synthesis](../../research/ca_routing/test_fabric.py#L211-L231) | BFS from zero reaches 32,768/32,768 fields; maximum shortest distance 21. The [arrival-order classifier](../../research/ca_routing/test_fabric.py#L37-L56) tests all eight triples simultaneously. Eight words meet this ADD interface; all 16 Boolean operations occur. The 17 selected representatives need at most nine isolated pulses. A pulse at site 3 turns AND 32766 into XOR 32710. On all 136 selected cases `schedule(1,…).query` checks the **sum/logic bit** against the oracle and strict restoration. |
| [all_adjacent_instructions](../../research/ca_routing/test_fabric.py#L232-L235) | All 289 ordered opcode pairs × 32 operand/carry triples = **9,248** runs against the [integer/Boolean oracle](../../research/ca_routing/test_fabric.py#L59-L67), including final carry. |
| [masked_carry_alias](../../research/ca_routing/test_fabric.py#L237-L240) | `(0,ADD,0)` and `(0,XOR,0)` agree on all 128 three-bit operand/carry triples. Zero below clears carry; zero above discards carry. |
| [all_six_bit_additions](../../research/ca_routing/test_fabric.py#L242-L244) | All `64×64×2=8,192` additions include carry-in. |
| [ripple_and_corruption](../../research/ca_routing/test_fabric.py#L246-L253) | All-ones plus one at 1, 8, 16, 17, 32 and 64 operand bits. On `5×15`, toggling switch 22 changes `3+1` from 4 to 2. Both runs restore their own field. |
| [constructive_reprogramming](../../research/ca_routing/test_fabric.py#L255-L273) | All 4,096 ordered state pairs on `3×2` checked by explicit walks and by counts. All 32,768 blank-to-target `3×5` cases by counts. At 8, 17 and 64 bits, count propagation checks blank → ADD → XOR with ADD suffix → blank. |
| [eight_bit_serial_boot](../../research/ca_routing/test_fabric.py#L275-L282) | 47,916 individual isolated walks load the full eight-bit ADD layout from zero, then strict `255+1` returns 256. |

The eight ADD fields I recovered with `sorted(s for s in histories(Grid(3,5)) if classify(s)==ADD)` were `9176, 9180, 13272, 13276, 25344, 25348, 29440, 29444`. The BFS history for 9180 is `0,0,1,2,2,9,9,12,12`. This enumeration concerns a specified interface with two other north outputs constrained; another interface may classify different patterns. [Search and classifier](../../research/ca_routing/test_fabric.py#L11-L56) · [Chosen opcodes](../../research/ca_routing/fabric.py#L6-L10)

I traced `Frame.run` with `sys.settrace` using the corruption test's two fields, reading the `north` mask at [line 137](../../research/ca_routing/fabric.py#L135-L143) before the update. In the ordinary run, 22→27 departs at tick 8 (label 2), 48→53 at tick 15 (label 3). With bit 22 flipped these departures move to ticks 15 and 20 (labels 9 and 8). The receiving marker labels are 8 and 7. Both edges still fire; their phase carries the distinction. The intervention changes one switch and can also affect other routes. [Test parameters](../../research/ca_routing/test_fabric.py#L249-L253) · [Phase convention](../../journal/ca_program_reflect.md#L71-L83)

#### Read cost versus setup cost

For `n` operand bits, `m=n+1`. Area is `(m+2)×5m`, external read pulses `6m+2`, last sample tick `8m` (zero-based), scheduled updates `15m+3` including drain. The largest label `9m+2` plus maximum coordinate sum `6m` bounds the last possible visit by tick `15m+2`. These are schedule counts, with no assertion of optimality. [Derivation](../../journal/ca_program_reflect.md#L71-L83) · [Implementation](../../research/ca_routing/fabric.py#L179-L208)

| Operand bits | Grid (sites) | Read pulses | Last sample / updates | Blank → all ADD, west-only setup | Verification |
|---:|---|---:|---:|---:|---|
| 8 | 11×45 (495) | 56 | 72 / 138 | 47,916 | [Explicit walks](../../research/ca_routing/test_fabric.py#L275-L282); [model loads layout](../../research/ca_routing/model_replay.py#L147-L150) |
| 17 | 20×90 (1,800) | 110 | 144 / 273 | 53,674,274 | [Count propagation](../../research/ca_routing/test_fabric.py#L268-L273); [model loads layout](../../research/ca_routing/model_replay.py#L151-L152) |
| 64 | 67×325 (21,775) | 392 | 520 / 978 | 24,791,837,651,566,668,841,256 | [Count propagation and bit-mask simulation](../../research/ca_routing/test_fabric.py#L246-L273) |

I recalculated each number with `f=schedule(n+1,a,b)`, `g=f.grid`, `target=layout((ADD,)*(n+1))`, `k=g.write_counts(0,target)`, `sum(k)` and `g.settle_counts(0,k)==target`; I counted the set bits in `f.inputs` for read pulses. I used `(173,107)` for eight bits and `((1<<n)-1,1)` otherwise. The 17-bit setup total is in the [journal](../../journal/ca_program_turbo.md#L26-L29); the test itself asserts the target, without asserting that numeric total. These setup figures count pulses. The loader omits idle ticks and supplies no wall-clock measurement. [Compiler and evaluator](../../research/ca_routing/fabric.py#L41-L92)

### Inferences

- At least `16^n` different word functions follow from logic-only programs: at a differing digit choose inputs witnessing the differing truth tables. There are `17^n` strings including ADD, but the masking example refutes counting every string as a distinct function in general. At eight bits this argument gives a lower bound of 4,294,967,296 without enumerating those programs. [Capacity argument](../../research/ca_routing/README.md#L111-L115) · [Alias](../../research/ca_routing/test_fabric.py#L237-L240)
- For this orientation and a single `120×90` plane, `5(n+1)≤90` limits the layout to 17 operand bits. The large setup counts show why initializing a field in host memory and writing it with external pulses should be costed separately. [Plane](../../research/aie_file_input/filter_reference.py#L1-L3) · [Geometry](../../research/ca_routing/fabric.py#L164-L184) · [Replay initialization](../../research/ca_routing/model_replay.py#L54-L66)

### Gaps

The Lean header points to the README for the geometric argument; the detailed induction is in [the journal](../../journal/ca_program_reflect.md#L69-L83). There is no machine-checked equivalence between general timed rectangles and `ripple`, between the Python and Lean implementations, or between `write_counts` and arbitrary physical loading histories. Single-slice synchronous tests sample the result bit; the carry contract is checked by comparator evaluation and exercised in connected words. The evidence gives no minimum-cost loader over all protocols and no demonstration that the balanced word circuit changes its program while adding. [Lean scope](../../research/ca_routing/Routing.lean#L1-L6) · [Slice tests](../../research/ca_routing/test_fabric.py#L211-L282) · [Limits](../../research/ca_routing/README.md#L117-L121)

## 3. What did the convolution replay and the earlier Moto records establish?

### Takeaway

The fixed coefficients implement the routing rule on binary inputs under the measured integer model. The CPU replay reproduced the full map digest; the archived Moto jobs support that model on **different weights and inputs**. No routing job, device feedback loop or routing performance measurement is present in these records. [Replay](../../research/ca_routing/model_replay.py#L1-L15) · [Device record](../../research/aie_file_input/devonn.md#L3-L16) · [Earlier report](../../reports/MediaTek%20AIE%20on%20Moto%20G%20Power.md#L1-L16)

### Cited Findings

#### Arithmetic and host boundary

- `Q(s)=min(127,max(0,floor((s+8)/16)))`. On binary inputs `E=Q(6p+6b)=p∧b`, `N=Q(16p−16b)=p∧¬b`, `H=Q(16b−16p)=b∧¬p`. Then `p′=Q(8E_west+8N_south)` maps either one or two arrivals to 1; `b′=Q(16N+16H)` is XOR. Lean `coefficients` covers 64 Boolean center/west/south contexts **assuming Q**. In the image, north decreases row index, so west and south are taps 3 and 7. Tap 4 is center. [Lean](../../research/ca_routing/Routing.lean#L10-L23) · [Weights and scatter](../../research/ca_routing/model_replay.py#L12-L47) · [Quantizer and taps](../../research/aie_file_input/network_test.py#L101-L140)
- `encode` accepted the two-plane zero input with 1,168 logical signed bytes (16 mix + 1,152 filters; 10 nonzero), 345,600 encoded source bytes and a 5,152-byte coefficient patch. Logical entries have magnitude ≤16; spatial absolute sums are 16, 32, then zero. Loop 64 represents each input `v` with six copies of `v//4` and two of `v%4` at even rows and columns. Loop 65 duplicates eight hidden responses into 16 lanes; loop 66 computes 16 spatial outputs with zero padding. The C code writes the patch at `[326400,331552)` within the existing allocation. [Encoder](../../research/aie_file_input/network_test.py#L65-L98) · [Packing](../../research/aie_file_input/devonn_adapter.py#L17-L23) · [Client](../../research/aie_file_input/devonn.c#L306-L317) · [Native mapping](../../research/aie_file_input/devonn.c#L351-L405) · [Scale derivation](../../research/aie_file_input/devonn.md#L83-L105)
- `model_replay.py` calls `encode` **once** to hash the weights. Every tick calls `net.reference(p+b,MIX,FILTERS)` on the logical arrays. That reference builds loop 64 from the inputs and computes loop 65 directly from the input pair; it never consumes the packed patch or runs the native encoding pipeline. It convolves the hidden map for loop 66. No call to `run_network` or `submit` occurs. [Driver](../../research/ca_routing/model_replay.py#L67-L95) · [Encoder call](../../research/ca_routing/model_replay.py#L118-L123) · [Reference vs device entry point](../../research/aie_file_input/network_test.py#L105-L158)
- The host initializes each field, injects scheduled pulses, samples the specified clocks, unpacks output channels 0/1 as the next pulse/switch planes, and deletes pulses that have exited each rectangle. One blank row/column separates adjacent rectangles. The scatter comparison and digest include exits before masking. No mask separates digits of one word. `expected_maps` checks every byte each tick; `frame.run` supplies a **post-run** check on assembled answers, final switches and zero pending pulses. Neither oracle supplies the next state. [Batch feedback and checks](../../research/ca_routing/model_replay.py#L18-L95)

#### Full scalar run

| Batch in execution order | Cases | Full-plane ticks | Scope |
|---|---:|---:|---|
| `3x3 B=0 at 5` | 2,048 | 48 | 512 starts × 4 input pairs |
| `3x3 B=0 at 4` | 2,048 | 48 | same |
| `3x3 B=0 at 6` | 2,048 | 48 | same; B=1 duplicates earlier schedules |
| `3x5 slices` | 136 | 18 | 17 selected fields × 8 triples |
| `continuous stream` | 1 | 116 | boot from blank and eight frames without resets |
| `order memory` | 2 | 36 | blank, two writes and a common read |
| `eight-bit programs` | 17 | 276 | 173 and 107; each opcode repeated eight times, plus ADD suffix |
| `17-bit carry` | 1 | 273 | `131071+1=131072` |
| **Total** | **6,301** | **863** | [Case generator and assertions](../../research/ca_routing/model_replay.py#L118-L153) · [Earlier run](../../journal/ca_program_turbo.md#L31-L53) |

- The four rectangle capacities yielded by `locations` are 660, 450, 10 and 5 for `3×3`, `3×5`, `11×45`, `20×90`. Thus 2,048 small cases take four 12-tick batches, and 17 eight-bit programs take two 138-tick batches. The three blank-stream cases have explicit histories. Other cases directly receive the initial field. [Packing and initialization](../../research/ca_routing/model_replay.py#L41-L66) · [Batch loop](../../research/ca_routing/model_replay.py#L125-L142)
- For `173,107`, the driver explicitly asserts XOR 198, AND 41, OR 239, ADD 280. I additionally compared all 17 uniform programs in opcode order `0..16` via `compute([op]*8,173,107)` and `oracle([op]*8,173,107,0)`: both gave `0,16,132,148,66,82,198,214,41,57,173,189,107,123,239,255,280`. This is one operand pair. [Driver assertions](../../research/ca_routing/model_replay.py#L147-L152) · [Oracle](../../research/ca_routing/test_fabric.py#L59-L67)
- Per tick the maps contain `240×180×16=691,200` bytes and twice `120×90×16=172,800`, totaling `1,036,800`. Across 863 ticks: `596,505,600 + 149,126,400 + 149,126,400 = 894,758,400`. I recounted using the same cases, order, placements, injections and exterior clearing, feeding loop 66 from `expected_maps` forward in a separate scatter-only pass. Hashing loops 64, 65, 66 in that order reproduced the scalar digest below. All bytes were binary; counts of ones were 3,723,150, 3,588,500 and 1,858,920 respectively, leaving **885,587,830 zeros**. The byte total measures comparison coverage. Padding, duplicates, inactive lanes and repeated histories preclude interpreting these bytes as independent trials. [Shapes](../../research/aie_file_input/devonn.py#L31-L36) · [Scatter and hash order](../../research/ca_routing/model_replay.py#L18-L38) · [Feedback](../../research/ca_routing/model_replay.py#L67-L95)

| Reproduced object | SHA-256 |
|---|---|
| [Logical coefficients](../../research/ca_routing/model_replay.py#L118-L121) | `c9a5f35dbebc55ad1b52d4dc0b86160841bda5d8275adbeaa2ab018a03f4b006` |
| [Packed coefficients](../../research/ca_routing/model_replay.py#L118-L121) | `285e7b6dd606a305394db2476292bff803bf22ae32cb7d2d5f3a3c723b9d186d` |
| [All modeled maps, tick order](../../research/ca_routing/model_replay.py#L80-L86) | `4175644e342967e16848243bb619c6a1ca2e7f4c92df9f3d77922f3c1548c732` |

The preceding row demonstration also reran successfully by executing the unchanged [Python block in `ca_routing_raw.md`, lines 18–79](../../journal/ca_routing_raw.md#L15-L80) from `research/aie_file_input` with `python3 -S`. Its output was `64 local cases; 256 increments; 2,048 partial words; 16 streamed pulses; collision merged`. Its port sequence `0,1,0,2,0,1,0,3,0,1,0,2,0,1,0,4` uses **injection order**, reconstructed from departure clocks and columns, with an extra hidden-channel observation. This experiment has a richer observer than the single nine-cell answer. [Row result](../../journal/ca_routing_synth.md#L3-L7) · [Readout and sorting](../../journal/ca_routing_raw.md#L29-L33) · [Stream](../../journal/ca_routing_raw.md#L63-L72)

#### Archived phone evidence, checked offline

- The records identify a Moto G Power 5G (2023) XT2311-4, Android 14 `U1TO34.1-157-5`. Within the fixed detector schedule, four jobs on the same inputs varied spatial filters, then pointwise mix, then restored both. Changing filters alone changed **170,187/172,800** final bytes with all earlier bytes equal. Changing the mix next changed 125,096 hidden and 169,290 final bytes. The repeat recovered the 1,717,200-byte payload, which includes a 680,400-byte pyramid in addition to the three maps. The earlier 2,419,200 figure counts only loop 66 across 14 programmable jobs. [Job ledger, records 11–14](../../research/aie_file_input/evidence/jobs.jsonl#L11-L14) · [Layout](../../research/aie_file_input/devonn.md#L36-L47) · [Capture replay assertions](../../research/aie_file_input/test_devonn.py#L125-L162) · [Report scope](../../reports/MediaTek%20AIE%20on%20Moto%20G%20Power.md#L3-L16)
- `python3 -S research/aie_file_input/test_devonn.py -v` completed `Ran 21 tests in 2.629s`, `OK (skipped=3)`: **18 passed**, including the four original two-stage captures checked against the scalar reference. The optional NumPy matrix comparison, external ITS chart and matched vendor ELF checks were skipped. The earlier journal reports a run with those resources; this audit did not reproduce the fully provisioned 21/21. [Skip conditions](../../research/aie_file_input/test_devonn.py#L164-L165) · [Chart](../../research/aie_file_input/test_devonn.py#L212-L218) · [Matrix comparison](../../research/aie_file_input/test_devonn.py#L278-L290) · [Earlier claim](../../journal/ca_program_turbo.md#L55)
- `python3 -S research/aie_file_input/audit.py` passed: 12,020,400 payload bytes checked against archived predictions, 1,209,600 loop-66 bytes, seven frames, IRQ counter 591→598, two setup controls, median off-CPU interval 11,826 µs. This command checks recorded hashes and trace ordering. The regression suite also checked 9,314 changed bytes confined to channel 12 after one tap change, 170,474 changed bytes with identical final map under compensating permutation, and all 16,384 ordered 7-bit input pairs across two outputs. Those pairs cover pointwise inputs for the tested weights. [Audit code](../../research/aie_file_input/audit.py#L98-L130) · [Trace example](../../research/aie_file_input/evidence/traces.txt#L286-L299) · [Numeric checks](../../research/aie_file_input/test_devonn.py#L258-L276) · [Challenge limits](../../research/aie_file_input/red_team.md#L23-L43)
- I checked `devonn.digest(packed) in devonn.recorded_kernels()` for the cellular patch: **False**. That function reads the pinned original ledger and challenge predictions. The recorded jobs support the arithmetic over their tested inputs; no recorded patch matches the cellular one. [Digest registry](../../research/aie_file_input/devonn.py#L43-L60) · [Original jobs](../../research/aie_file_input/evidence/jobs.jsonl) · [Challenge hashes](../../research/aie_file_input/evidence/predictions.json#L1-L69)

#### Source digests

SHA-256 of local file bytes (`shasum -a 256`); I rechecked the five routing files, five program journals and main arithmetic/encoding sources after the runs. Relative links point to the audited working-tree files.

| Input | SHA-256 |
|---|---|
| [ca_routing/README.md](../../research/ca_routing/README.md) | `1bbcb84df89a723a4ec417cbf21f62e80904824d27232755a824349baabff5c7` |
| [Routing.lean](../../research/ca_routing/Routing.lean) | `776cf016667dd44b05f598ee77acfe5a26eccd53b95a4df9d4fd669f68979ad6` |
| [fabric.py](../../research/ca_routing/fabric.py) | `de005562fbe6e40272aa65bd3d46c7e06673c3faeb31cc5bbfecdc898d116887` |
| [test_fabric.py](../../research/ca_routing/test_fabric.py) | `518873db7a0e8ea547013c54037824a8b2303aceff7e24541d845f85522b98a1` |
| [model_replay.py](../../research/ca_routing/model_replay.py) | `d9a220e4f2fe6c061a9054564252ae110b2405948bb24cd82ff2bf2ec9261db5` |
| [ca_program_raw.md](../../journal/ca_program_raw.md) | `c2df1fec76b581675a1cd90997c0a0f4c5b33c09c51da89f0997d5f46c1b22df` |
| [ca_program_nodes.md](../../journal/ca_program_nodes.md) | `6ab9630a6aec21ef8e7d7d81c75147ef1542eaecd2467ae2e8c11a0093eabcdd` |
| [ca_program_reflect.md](../../journal/ca_program_reflect.md) | `377c5e0da69f4c71dda00a95851cd7b05686a41f29ea52f06ea21352027f684a` |
| [ca_program_turbo.md](../../journal/ca_program_turbo.md) | `30592568cba38b3423fe9b30b4e4ed11134116314bcc267d35a621b9d5d4bf8c` |
| [ca_program_synth.md](../../journal/ca_program_synth.md) | `70454e462219daa5b7317c7cbf72f5ec1b07db951788a1c5ee1062e7e2b6b88f` |
| [ca_routing_raw.md](../../journal/ca_routing_raw.md) | `cbc495349e77cd1609edd971a94d135143281c94bb0d172ef7ca9b2a8aae8e44` |
| [ca_routing_synth.md](../../journal/ca_routing_synth.md) | `84497dac1236537604d8ed2aa3d594452ce69d0cf636d0240140c0111d3d9997` |
| [network_test.py](../../research/aie_file_input/network_test.py) | `cd4406b7b93802613426efe2dc673527e42e38c995fec525a2de066f0b1a7e2f` |
| [filter_reference.py](../../research/aie_file_input/filter_reference.py) | `61ed1d5f1bbecb1b6e04aebcfe85414712a5421b4f8276d6d8ca8ca3aa653bfd` |
| [devonn.py](../../research/aie_file_input/devonn.py) | `c692dc556e790c5efae0303b4dbb6d7886e70cb46a7a02c07c46368109cec16e` |
| [devonn_adapter.py](../../research/aie_file_input/devonn_adapter.py) | `1cf9118acd1d02c8396f6a0da9a83582e6727d4daa5063f810b8495e31938464` |
| [fdvt_adapter.py](../../research/aie_file_input/fdvt_adapter.py) | `08abf99e98d79d5b7dcc14850c68432f35e74d5652218310e06108b1758f271d` |
| [devonn.c](../../research/aie_file_input/devonn.c) | `2342fc8a4e971cbd01f52fbc7d6467491752462b9bfd1f26a34795a4b70ce429` |
| [devonn.md](../../research/aie_file_input/devonn.md) | `728a5164ffa2c079ce1f8ef230aa9728f87174281816a8d744fe3ccc877458e5` |
| [test_devonn.py](../../research/aie_file_input/test_devonn.py) | `b6d7e45b4b2825cbaef21eedf2e3eaa453e1b68498d3062916cada989fca97ab` |
| [audit.py](../../research/aie_file_input/audit.py) | `5d01eb68135a2db87c8919b7fea82fa248c7c733b6dd1e91655739236776fd62` |
| [red_team.md](../../research/aie_file_input/red_team.md) | `70af0f7bf9ca1ab30e92183fd94bfe32c3b4f386c7e7274802067a051f873af9` |
| [jobs.jsonl](../../research/aie_file_input/evidence/jobs.jsonl) | `4d500e15a1deec975eebfc294104efc813cbf10f03b5a8713f2df1183d53aa80` |
| [predictions.json](../../research/aie_file_input/evidence/predictions.json) | `a404baad3d282cae635a61fb922096548f9dc6ff7959f18796def542e584246d` |
| [challenge.xz](../../research/aie_file_input/evidence/challenge.xz) | `c9b440d5156a6ffd4b81f5f9ae852e2ac2ca996d1591f2a2b60353326860d12d` |
| [traces.txt](../../research/aie_file_input/evidence/traces.txt) | `f2355dfb50e65f0d1f4493f0a134b57ef9403e2bd5240e30bd23e509db8b0b4a` |
| [Earlier Moto report](../../reports/MediaTek%20AIE%20on%20Moto%20G%20Power.md) | `2f38ecce84f5ea848878a561b8ad163ee8b9a5b0e7ed18e8e1b413a6ba90a963` |
| `lean-4.23.0-darwin_aarch64/bin/lean` | `c89073b8a577a5914ead7b740d2ad996af1ad5ad5b4bfc2825e0bce2f01b6aa4` |

### Inferences

- What changes is the logical routing induced by stored bits and pending pulses. The nearest-neighbor graph, quantizer and coefficients remain fixed. The scalar model and independent binary scatter agree byte-for-byte for this schedule. They share the host's case specifications, injection timing, placement and observation convention, so this agreement alone cannot validate those design choices. The Lean specification, walk oracle and integer oracle give separate checks at their stated levels. [Dependencies](../../journal/ca_program_nodes.md#L11-L19) · [Replay](../../research/ca_routing/model_replay.py#L54-L95) · [Oracles](../../research/ca_routing/test_fabric.py#L26-L67)
- The previous device evidence is strongest when combining numeric interventions with completion and trace evidence. A successful dequeue alone can occur without feature writes under the documented mock control. The recorded 12.644 ms median is an interval for the **whole earlier detector job**; multiplying it by 863 would not measure a routing run. [Trace and mock limits](../../research/aie_file_input/red_team.md#L61-L80) · [Timing definition](../../research/aie_file_input/devonn.md#L120-L126)

### Gaps

No phone was contacted. Model agreement and a packable coefficient array leave actual device execution of these weights, feedback between jobs, autonomous operation, sustained throughput, energy and speedup open. The older captures rely on the integrity of the handset and host; neither remote attestation nor exhaustive coverage of all neighborhoods and weights is available. The demonstrated circuits provide no evidence of instruction fetch, general-purpose execution or priority over other work. [Limits of the cellular result](../../research/ca_routing/README.md#L117-L121) · [Device trust and coverage](../../research/aie_file_input/red_team.md#L5-L7) · [Tested domain](../../research/aie_file_input/red_team.md#L41-L43)
