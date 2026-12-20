# Computing with cellular routing: persistent switches, local programs and recurrence

## Which established models let pulses change a persistent direction or route, or store programs as local states?

### Takeaway

There are direct precedents for three different mechanisms: a switch that alternates on every visit, a particle that reads or changes a route according to its incoming direction, and a cell that rewrites a neighbor's truth table. Moltar uses the first mechanism; its timed mergers let data change the operation performed on a later input. — [Margenstern, §2.1, Figs. 1–2](https://arxiv.org/pdf/2102.04292#page=3); [Morita, §2.2, Figs. 1–2](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=2); [Macias, §2](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=3); [Moltar, “The nine-cell experiment”](../../research/ca_routing/README.md#the-nine-cell-experiment).

### Cited Findings

- **Reference rule.** Coordinates increase east and north. The switch at `(x,y)` is bit `x+width*y` of the field. Each tick: inject, observe, then update synchronously. An occupied site sends one pulse north for old `b=0` or east for old `b=1`, then complements `b`. Empty sites hold. Thus `b′=b XOR p` and `p′=(p_W AND b_W) OR (p_S AND NOT b_S)`. Coincident internal arrivals become one occupied visit; exits disappear. The Python runner rejects injection onto an occupied site. The rule retains no tag for the incoming side. — [README, rule and diagram](../../research/ca_routing/README.md#the-nine-cell-experiment); [`Grid.edges`, `Frame.run`, lines 35–39, 112–148](../../research/ca_routing/fabric.py#L112).
- **One-bit alternation.** In a switch graph, the train at `v` takes successor `s_i(v)` for the old switch value `i` and flips that switch. The two successors can form cycles. Manuell gives a four-bit counter diagram. In the mechanical Digi-Comp II, a ball flips a toggle as it is routed; a separate class of manually set switches keeps its setting. These serial models do not define Moltar's synchronous two-arrival OR. — [Graham Manuell, *A simple lower bound for ARRIVAL* (2021), §1, pp. 1–2](https://arxiv.org/pdf/2108.06273#page=1); [Scott Aaronson, Digi-Comp II post (2014), opening description of toggles and switches, informal source](https://scottaaronson.blog/?p=1902).
- **Railway logic separates three switch contracts.** In an active crossing a locomotive enters the stem and leaves by the selected branch. A fixed switch retains its selection; an active-only flip-flop changes it on each passage; a memory switch selects the branch of its last *passive* passage (branch to stem). The bit module has a read entry `R` with exits `E0,E1` and a write entry `W` which complements the bit and returns at `E`. Dispatchers remember which instruction to return to. The CA construction implements switches with forks, controllers and signaling paths. — [Maurice Margenstern, *A strongly universal cellular automaton on the heptagrid with seven states* (2021), §§2.1–2.2, Figs. 1–3](https://arxiv.org/pdf/2102.04292#page=3), [§3.2, Figs. 16–17](https://arxiv.org/pdf/2102.04292#page=15). Its substrate is a hyperbolic tiling.
- **A direction-sensitive switch.** Morita's rotary element (RE) stores a horizontal or vertical bar and has four input and four output directions. A parallel particle goes straight, leaving the bar unchanged. An orthogonal particle turns right and rotates the bar by 90°. The bar holds its orientation when idle; simultaneous multiple inputs are outside the specified particle alphabet. An output can feed at most one input, including one on the same RE. The paper gives a partitioned cellular automaton (CA) realization in which the whole RE occupies a pattern of cells. — [Kenichi Morita, *A Simple Universal Logic Element and Cellular Automata for Reversible Computing* (2001), §§2.1–2.2, Figs. 1–2, Table 1](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=2), [§4, Figs. 9–10](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=11).
- **A moving signal changes the next signal's interpretation.** In a ternary hexagonal CA, Adamatzky and Wuensche report colliding seven incoming glider types with four configurations of the stationary structure `E6`. Its configuration is the internal state and the outgoing glider type is the output. In Fig. 19, `(Α,a)→(Β,b)` and `(Β,a)→(Α,d)`; Fig. 21 gives the corresponding alternating `bd` stream from `Α` under repeated `a`. Their separate memory example reads **and erases** a bit; §8 lists nondestructive reading and restorable sensors as open design problems there. — [*Computing in Spiral Rule Reaction-Diffusion Hexagonal Cellular Automaton*, *Complex Systems* 16 (2006), 277–297, §7, pp. 293–295, Figs. 18–21](https://content.wolfram.com/sites/13/2023/02/16-4-1.pdf#page=17); [§4, Figs. 10–11](https://content.wolfram.com/sites/13/2023/02/16-4-1.pdf#page=10); [§8, p. 295](https://content.wolfram.com/sites/13/2023/02/16-4-1.pdf#page=19).
- **Actual neighbor-written programs.** In Macias's Processing Integrated Grid (PIG), a four-sided cell has a 16-row × 8-column table addressed by four data inputs. In data mode it produces four data and four control outputs. In control mode a system clock shifts new table bits in and old ones out. Cell X configures Y to assert control toward Z and forward X's data. Macias reports both an adjacent-cell copier and a counter that constructs another stage on impending overflow. The related Cell Matrix paper describes the independent local configuration modes and clock edges. — [Nicholas J. Macias, *The PIG Paradigm*, NASA/DoD Workshop on Evolvable Hardware (1999), §2, Figs. 2–4](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=3), [§3, items 1 and 5](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=4); [Lisa J. K. Durbeck and Macias, *The Cell Matrix: an architecture for nanocomputing*, *Nanotechnology* 12 (2001), §2.1.2](https://www.cellmatrix.com/entryway/products/pub/ForesightIOP.pdf#page=4).
- **Locally stored program with no rewriting.** Goles et al. encode spatially varying signed-majority rules in a uniform CA by storing each cell's sign vector alongside its changing state and holding that vector fixed. Their symmetric variant combines the signs at both ends of an edge. This is a precise example of configuration carried as local state. — [Goles, Montealegre, Perrot & Theyssier, *On the complexity of two-dimensional signed majority cellular automata*, JCSS 91 (2018), 1–32, HAL v2 PDF p. 7](https://hal.science/hal-01472161/document#page=7), [DOI](https://doi.org/10.1016/j.jcss.2017.07.010).

### Inferences

- The closest single-visit match is the active flip-flop after identifying both possible incoming sides with its stem. One isolated pulse in Moltar reads the old bit through its exit and complements it. Two separated pulses read it without net change: the early/late exits are `N,E` for 0 and `E,N` for 1. A consumer must distinguish those times, and both outgoing pulses need destinations. An arrival on a chosen side cannot by itself assign that side as the next route. — [Rule](../../research/ca_routing/fabric.py#L112); [railway contracts, Fig. 1](https://arxiv.org/pdf/2102.04292#page=3).
- **Dynamic logical geometry** has a concrete meaning here. At a fixed field each site has one selected outgoing edge; the next occupied visit changes that selection. Under the balanced protocol the field specifies which output receives the earlier of two arrivals, and the second visit restores it. A lost visit can change that comparison on the next frame. Neither the physical neighbor graph nor an arbitrary cell truth table is rewritten. — [Moltar, §§2–4](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration); [PIG, §2](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=3).
- A useful causal control already exists: two schedules with the same isolated pulse counts leave fields `41` and `9`, differing only by bit `32`; the observed tables are AND and XOR. Transplanting that bit exchanges the functions; serializing the histories removes the difference. This tests the mechanism more directly than displaying two differently seeded runs. — [Local test `test_order_and_state_transplant`](../../research/ca_routing/test_fabric.py#L119).

### Gaps

- The spiral-rule paper's prose about the reset operator `Α` gives `c→a`, whereas the `Α,c` entry in Fig. 19 gives output `b`. I use the repeated-`a` example above, for which Figs. 19 and 21 agree. I did not reproduce the glider collisions or the PIG counter in hardware. — [Published pp. 293–295](https://content.wolfram.com/sites/13/2023/02/16-4-1.pdf#page=17); [PIG, §3, item 5](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=5).

## Does a targeted 3×3 switching precedent actually exist?

### Takeaway

**Yes.** Morita diagrams a three-row, three-column circuit of nine stateful rotary elements implementing a sequential machine; Macias diagrams nine neighbor-programmable cells. Neither figure specifies Moltar's six-pulse open-grid protocol. — [Morita, Table 2 and Fig. 4](https://arxiv.org/pdf/1309.1264#page=4); [Macias, Fig. 2](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=3); [Moltar schedule](../../research/ca_routing/fabric.py#L151).

### Cited Findings

- **Nine switches doing a state transition.** I checked the diagram itself. In Morita's Fig. 4 each of three columns represents one machine state. Two signal rows correspond to the two input/output symbols, and the bottom row holds a one-hot mark: the selected column's bottom RE is horizontal; the other eight REs are vertical at rest. A particle identifies a state/input combination, removes the old mark, follows a dedicated connection and sets the new one. Table 2 gives `q1,a2 → q3,b2`. The return connections are part of the circuit. — [Morita, *Reversible Logic Elements with Memory and Their Universality*, MCU 2013, EPTCS 128, §3, printed p. 6, Table 2 and Fig. 4](https://arxiv.org/pdf/1309.1264#page=4); [earlier survey draft, Theorem 2.5, Figs. 15–16 and Tables 3–4, PDF pp. 12–14](https://hiroshima.repo.nii.ac.jp/record/2008964/files/TCS_395_101.pdf#page=12).
- **Nine programmable cells.** Macias explicitly captions Fig. 2 “Sample two-dimensional 3x3 grid of PIG cells.” Durbeck and Macias label Fig. 1 “3x3 Cell Matrix” and show the X–Y–Z reconfiguration path in Figs. 2a–b and the accompanying text. These are architecture illustrations. The expanding counter described elsewhere uses additional circuitry. — [Macias 1999, §§2–3, Figs. 2–4 and item 5](https://www.cellmatrix.com/entryway/products/pub/eh.pdf#page=3); [Durbeck & Macias, *Defect-tolerant, fine-grained parallel testing of a Cell Matrix*, §2, PDF pp. 3–4](https://www.cellmatrix.com/entryway/products/pub/itcom.pdf#page=3).
- **What would be an exact match here?** On Moltar's 3×3 square the answer is occupancy of site 8 at tick 6 of 12. Sites 1 and 3 receive `A` at tick `0/4` and `B` at `1/late_b` for `1/0`; site 0 receives at 2 and 6, site 2 at 7, site 6 at 9. With `late_b=5` every field restores and the 512 words cover all 16 two-input functions. With `late_b=4`, `00` sends `43→283→139→187→43` (AND→NOR→NAND→OR→AND); the answer uses the **old** mode. The other three symbols hold. — [README, timing and mode tables](../../research/ca_routing/README.md#the-nine-cell-experiment); [Lean `gates`, `coldStart`, `allStates`, `oneFrame`, `streams`](../../research/ca_routing/Routing.lean#L89).

### Inferences

- Count **elements**, physical sites, channels, timing and the transition alphabet separately. Morita's REs admit direction-sensitive, state-preserving passes and separately wired returns; the PIG has writable multi-bit tables with control lines; Moltar flips on every occupied tick and discards multiplicity. A layout with nine REs need not fit nine cells when embedded in a CA. — [RE realization, Fig. 10](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=11); [Cell Matrix, §2.1.2](https://www.cellmatrix.com/entryway/products/pub/ForesightIOP.pdf#page=4); [local rule](../../research/ca_routing/README.md#the-nine-cell-experiment).
- The clean comparison is **one fixed input's transition on stored states**. Morita's `a1` maps both `q1` and `q2` to `q2` with different outputs `b1,b2`. The pair (next state, output) retains the distinction. Below I derive why that very transition cannot be implemented on a closed finite code of settled Moltar fields with one fixed, open-loop input history. — [Table 2](https://arxiv.org/pdf/1309.1264#page=4); [`Frame.run`](../../research/ca_routing/fabric.py#L112).

### Gaps

- **Coverage through 2026-12-19.** I searched for 3×3/3x3/nine-element switches, stateful rotary circuits, toggle and ball machines, railway logic, glider memory, collision routing, self-reconfiguring grids and CA circuit simulation. I checked the drawings and contracts above, including the earlier Morita survey. I did not establish a prior instance with the same nine-site update, timing, merger, readout, restoration and mode cycle. This targeted English-language search cannot establish priority, minimality or novelty; it was not a systematic patent or exhaustive non-English search. — [Fig. 4 comparison](https://arxiv.org/pdf/1309.1264#page=4); [Fig. 1 comparison](https://www.cellmatrix.com/entryway/products/pub/itcom.pdf#page=3); [local specification](../../research/ca_routing/README.md#the-nine-cell-experiment).

## Which capabilities distinguish a programmable open DAG, a programmable CA and a general-purpose computable model?

### Takeaway

Programmability concerns what a stored configuration can select. Repeating an operation on newly supplied frames, sustaining activity without input, simulating a Turing machine and simulating the dynamics of every CA impose different requirements. — [Moltar, “Interpretation and limits”](../../research/ca_routing/README.md#interpretation-and-limits); [Goles et al., Definition 5 and Propositions 10–11](https://hal.science/hal-01472161/document#page=14); [Ollinger, §2](https://arxiv.org/pdf/0906.3213#page=2).

### Cited Findings

- **Programmable open directed acyclic graph (DAG).** Inter-site movement increases rank `x+y` by one. A finite `w×h` instance drains within `w+h−1` updates after the final injection, counting the departure update. The switches persist across idle time. Given a known field, west-edge visit counts computed row by row can program any target field. In that protocol a bottom row can require `2^w−1` pulses from blank. — [Moltar, §§2 and 6, `rowLaw`](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration); [`Grid.write_counts`](../../research/ca_routing/fabric.py#L61).
- **Finite-state programmability.** Starting from zero, the isolated site sequence `0,0,0,3` loads the four-mode AND state. The Lean file contains a stream induction on the exact next field. For two `00` timing symbols `E` (`late_b=4`) and `D` (`late_b=6`), `ED` and `DE` from zero settle at 48 and 272; the same balanced `01` read then gives 0 and 1. The four-mode cycle alone counts `00` modulo four. — [Lean `orderMemory`, `boot`, `oneFrame`, `streams`](../../research/ca_routing/Routing.lean#L163); [timing argument, §4](../../journal/ca_program_reflect.md#4-changing-an-operation-while-computing).
- **A programmable CA.** A uniform synchronous finite-state local map can include persistent routing/configuration information in its alphabet. Goles et al.'s stored signs illustrate a static program; a changing local memory is an additional capability. They require a fixed block size, a common delay `Δ`, compatible abutting ports and correctness in **every** valid tiling. Their wiring set includes every distinct incoming/outgoing side pair, NOP and MULTIPLY (FORK). Weak simulation guarantees the specified computation starting from the zero-output block type; reusable simulation requires correct transitions from every valid type, preserving validity. Different microscopic encodings of the same logical type are permitted. — [HAL PDF pp. 7, 13–15, Definition 5 and Remark 6](https://hal.science/hal-01472161/document#page=13); [Theyssier, *The Mirage of Universality in Cellular Automata*, §4, pp. 9–10](https://arxiv.org/pdf/2112.01090#page=9).
- **Two universality tests.** In that framework weak AND/OR/CROSS *with the wiring set* suffices to simulate a 1D CA along successive diagonals and obtain Turing universality. Reusable AND/OR *with the wiring set* is equivalent to 2D intrinsic universality under the paper's convention. A crossing can then be synthesized dynamically. The non-uniform symmetric signed-majority example has weak AND/OR/CROSS and Turing universality, yet fails intrinsic universality. The paper also gives a positive reusable example. — [Goles et al., Theorem 4 and Fig. 1](https://hal.science/hal-01472161/document#page=11), [Lemma 8](https://hal.science/hal-01472161/document#page=16), [Propositions 10–11, Figs. 4–5](https://hal.science/hal-01472161/document#page=20), [Theorems 18–19, Figs. 17–18](https://hal.science/hal-01472161/document#page=38); [Theyssier, PDF Theorems 3–4](https://arxiv.org/pdf/2112.01090#page=10).
- **Control and unbounded memory in an explicit machine.** Morita connects finite control to a semi-infinite array of tape modules. Read returns by one of two completion paths, write complements a symbol, and head shifts and reversible erasure have their own paths. A single initial particle on `Begin` suffices; the network routes subsequent operations internally. “Universal” for an RE in the 2013 paper specifically means realizing every reversible sequential machine by circuits of copies. The paper also identifies nonuniversal two-state elements. — [Morita 2001, §§3.2–3.4, Table 2, Figs. 4–8](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=5); [Morita 2013, Definition 2, Theorem 1 and Fig. 5](https://arxiv.org/pdf/1309.1264#page=3), [Theorem 3](https://arxiv.org/pdf/1309.1264#page=11).
- **Downhill carriers with a separate return mechanism.** Pitt's extended Turing Tumble uses an infinitely long board, unbounded pieces, linked gear bits, crossovers and new balls. Theorem 5.4 relates `2n` intercepted balls to `n` TM steps in the first construction. The one-hopper version uses polling and query balls; Theorem 6.9 counts *computing* balls. The later query-ladder replacement for long connections is expressly a sketch. — [Lenny Pitt, *Turing Tumble is Turing-Complete* (2021), §2.1 and Figs. 1–2](https://arxiv.org/pdf/2110.09343#page=7), [Fig. 8 and Theorem 5.4](https://arxiv.org/pdf/2110.09343#page=24), [§6, Fig. 9 and Theorem 6.9](https://arxiv.org/pdf/2110.09343#page=29), [Figs. 11–12 and caveat, pp. 35–37](https://arxiv.org/pdf/2110.09343#page=35).

### Inferences

- **Use a claim ladder.** For a programmable transducer fix the rule, ports, timing alphabet and decoder and vary only the stored state. For circuit universality supply a uniform construction for arbitrary finite circuits, including intermediate signals, routing, timing, ancillas and size costs. For general-purpose computation give a fixed interpreter or universal simulation, an effective program/input encoding, a source of arbitrarily extensible storage or fresh space and an output/halting convention. The evolution must make the data-dependent decisions. For intrinsic universality specify the block encoding, time scale and permitted translation, then simulate arbitrary local dynamics. The first property is demonstrated here; a finite-width adder establishes a particular scalable family. — [Local claims](../../research/ca_routing/README.md#building-a-word-from-connected-slices); [Morita, Fig. 8](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=10); [Goles et al., Definitions 5, 7](https://hal.science/hal-01472161/document#page=14); [Ollinger, Definitions 1–2](https://arxiv.org/pdf/0906.3213#page=3).
- **Fixed-location obstruction, derived here.** On the infinite square lattice an output at `(x,y)` depends only on initial sites with `x′≤x, y′≤y`. Thus an independently variable eastern neighbor block cannot transmit information west into a fixed disjoint block, even on a patterned background. This rules out all-orientation wiring and a west-moving shift under the fixed-block, no-translation convention. Goles et al. explicitly omit translation; Ollinger's rescalings allow it. The argument does not decide the moving-block version. — [Local dependency](../../research/ca_routing/README.md#the-nine-cell-experiment); [Goles et al., PDF p. 9, footnote 1](https://hal.science/hal-01472161/document#page=9); [Ollinger, §2, rescaling and definitions](https://arxiv.org/pdf/0906.3213#page=2).
- **Stronger finite-seed bound, derived here.** Extend exactly the north/east rule to the infinite plane. Start with finitely many pulses and finitely many exceptional switches on an all-north background, with no later input. Take a diagonal `d=x+y` beyond every exception and launch. Let `S_d` be the columns ever visited on it. Every first visit there goes north, so `S_d ⊆ S_(d+1)`. At most the original `P` pulses cross any diagonal, since each path advances one rank and paths only merge. Thus `|S_d|≤P`, and the nested sets stabilize to a finite set. Every surviving path has bounded, nondecreasing `x`, hence makes finitely many east moves. Eventually the traffic just translates north, leaving a wake of flipped bits. Exchange axes for an all-east background. This also excludes ongoing interactions in this particular infinite blank-start regime. — [Derivation from the update and open-motion invariant](../../journal/ca_program_reflect.md#6-what-does-not-scale-automatically); [exact rule](../../research/ca_routing/README.md#the-nine-cell-experiment).
- **Serious counterargument to making feedback a universal prerequisite.** Goles et al.'s Fig. 4 puts successive times of a simulated 1D world on fresh diagonals. A returning physical carrier is unnecessary in that construction. Morita instead reuses paths without copying the carrier. A fair alternative for Moltar is an infinite, effectively prepared patterned background with a moving logical frame. It would require a proof of supply, phase, boundary conditions and continuing computation on fresh space. Finite drain alone cannot settle it. — [Diagonal simulation, Proposition 10](https://hal.science/hal-01472161/document#page=20); [one-particle simulation, §§3.4 and 5](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=10).

### Gaps

- No simulation of an arbitrary machine or arbitrary CA was established here for this north/east update on periodic or general infinite backgrounds, moving encodings or continuously driven inputs. The finite-seed proof excludes those cases from its hypotheses. An unbounded input stream that already contains intermediate decisions would make the controller part of the machine. — [Scope of the local experiment](../../research/ca_routing/README.md#interpretation-and-limits); [simulation definitions](https://arxiv.org/pdf/0906.3213#page=3).

## How can a reusable operation drive another operation without external control between them?

### Takeaway

The repository already connects adders by a real carry edge. I also constructed and tested a stored choice of **AND or A** that conditionally decrements a downstream word, using one timed coincidence and the unchanged local rule; no intermediate observation controls any injection. — [Existing carry construction, §5](../../journal/ca_program_reflect.md#5-a-connected-arithmetic-circuit-of-arbitrary-finite-width); [runner used for the new experiment](../../research/ca_routing/fabric.py#L103).

### Cited Findings

- **Carry is a composable interface.** In a balanced frame the conserved label is `λ=t−x−y`. Distinct labels prevent mergers; one pulse on each incoming boundary edge gives two visits per site and one pulse per outgoing edge. The earlier label goes east for initial 1 and north for initial 0. A `3×5` ADD slice (word 9180) computes sum by probe presence and carry by an early north output. The next slice starts one column east and five rows north. The carry enters its middle south port directly; the other vertical inputs remain late. The schedule depends on width and operands and has no opcode argument. — [§§3 and 5, placement and timing](../../journal/ca_program_reflect.md#5-a-connected-arithmetic-circuit-of-arbitrary-finite-width); [`layout`, `schedule`](../../research/ca_routing/fabric.py#L164); [Lean `fullAdder`, `addition`](../../research/ca_routing/Routing.lean#L260).
- **What a circuit must pay for.** Fredkin and Toffoli distinguish a unit-time wire, a controlled swap, stored state in connected wires, and signal processing that uses initialized inputs and exports unused outputs. Their FAN-OUT has explicit inputs; their billiard-ball crossover distinguishes time-separated passage from an arrangement that works when particles would interact. Margolus gives a rest-particle crossing, complementary rails, constant streams, routing restrictions and a construction that sends signals back. — [Fredkin & Toffoli, *Conservative Logic* (1982), §§2.3–2.5, Figs. 1–3](https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/fredkin_toffoli82.pdf#page=6), [§3, Figs. 4–8](https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/fredkin_toffoli82.pdf#page=8), [§6, Figs. 14–18](https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/fredkin_toffoli82.pdf#page=15); [Margolus, *Universal Cellular Automata Based on the Collisions of Soft Spheres*, §§5.1–5.6, Figs. 5–9](https://arxiv.org/pdf/0806.0127#page=8), [Fig. 14](https://arxiv.org/pdf/0806.0127#page=17).

### Inferences

#### What leaves the nine-cell gate? Independent CPU enumeration

I ran all 512 initial words against all four balanced inputs in order `00,10,01,11`. For each of the six **individual outgoing edges**, I logged the label at departure, checked no merger, exactly one departure per edge, full restoration and drain, and compared occupancy at tick 6 to `gate(a,b).query(word)`. The table counts **3,072 (word, edge) pairs** for each decoder before filtering, with truth-table masks `Σ answer_i·2^i`. These are my results under the repository schedule. — [Input generator and observer](../../research/ca_routing/fabric.py#L151); [label argument, §3](../../journal/ca_program_reflect.md#3-how-six-pulses-restore-an-entire-program).

| Decoder on one edge | Mask: number of pairs |
|---|---|
| Early, `λ<2` | `0:2048`, `8:216`, `10:296`, `12:296`, `14:216` |
| Exact probe, `λ=2` | `0:1704`, `1:216`, `2:128`, `3:148`, `4:128`, `5:148`, `6:88`, `8:216`, `10:148`, `12:148` |
| Keep only edges taking exactly two distinct labels over the four inputs; earlier means 1 | `10:380`, `12:380` |

- **Consequence.** The strict two-slot outputs above transmit A or B. A single early threshold also admits AND and OR. Exact coincidence can expose XOR: word 9, north from site 8, gives labels `3,2,2,0`. Word 139 returns NAND at the site, but its north labels are `2,−1,0,−1` and east labels `3,2,2,0`. The probe sees the union of the two `λ=2` events. Connecting either edge alone loses some true cases. No word simultaneously delivered early A on **any** north edge and early B on **any** east edge. — [Basis: probe location and injection times](../../research/ca_routing/README.md#the-nine-cell-experiment); [runner for cross-check](../../research/ca_routing/fabric.py#L108).
- **Reproduction of the counts.** In `research/ca_routing`, use standard-library Python with assertions enabled (`python3 -B -S`). The coordinate walk below uses the public input schedule but computes departures independently of the runner's bit shifts. An exit key is the coordinate one step *outside* the grid. — [`gate`, `Frame.query`](../../research/ca_routing/fabric.py#L103).

```python
from collections import Counter
from fabric import gate

ab = [(0,0), (1,0), (0,1), (1,1)]

def trace(w, a, b):
    f = gate(a,b)
    p, out, init = set(), {}, w
    for t, mask in enumerate(f.inputs):
        for i in range(9):
            if mask >> i & 1:
                assert i not in p
                p.add(i)
        if t == 6:
            assert (8 in p) == f.query(init)
        q = set()
        for i in p:
            y,x = divmod(i,3)
            d = (w >> i) & 1
            w ^= 1 << i
            r = (x+d, y+1-d)
            if 3 in r:
                assert r not in out
                out[r] = t-x-y
            else:
                h = r[0]+3*r[1]
                assert h not in q
                q.add(h)
        p = q
    assert not p and w == init and len(out) == 6
    return out

cut, slot, two, cross = Counter(), Counter(), Counter(), 0
for w in range(512):
    rows = [trace(w,a,b) for a,b in ab]
    C = {}
    for e in rows[0]:
        r = [o[e] for o in rows]
        def mask(pred):
            return sum(int(pred(v)) << i for i,v in enumerate(r))
        C[e] = mask(lambda v: v < 2)
        cut[C[e]] += 1
        slot[mask(lambda v: v == 2)] += 1
        if len(set(r)) == 2:
            two[mask(lambda v: v == min(r))] += 1
    cross += int(any(C[x,3] == 10 for x in range(3)) and
                 any(C[3,y] == 12 for y in range(3)))
print(cut, slot, two, cross)
```

#### A reusable, data-dependent write: construction and falsification

**Hypothesis tested here.** A routed event can change a downstream register in the same rectangle, leaving the predicate and auxiliary routing cells restored. The design combines the local missing-visit intervention and binary row law with the railway distinction between read and complement-write. This construction is my deduction and CPU experiment; the external papers do not report it. — [Moltar, §§2–4](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration); [railway bit, Fig. 2](https://arxiv.org/pdf/2102.04292#page=3).

- **Geometry and contract.** For `n≥1` use width `W=n+3`, height 3. The lower-left 3×3 has word `256+u` in its own numbering: `(2,2)=1`, `(0,0)=u`, all other switches there zero. Top-row `(3+j,2)` stores bit `j` of little-endian `M`; all lower extension sites start at zero. Use the ordinary six balanced gate injections, plus `(3,0)` at `4+c` and `(x,0)` at `2x+4` for `4≤x<W`. Here `c` is an external write enable; it can stay fixed at 1. The schedule never sees `u`, `M` or any intermediate result. Use `n+6` injected pulses and `2W+6` ticks including drain. — [Underlying timing and switch conventions](../../research/ca_routing/fabric.py#L112).
- **Prediction.** At `(2,2)`, tick 6, `f=A AND (u OR B)`. The next word is `M′=(M−c·f) mod 2^n`. Exactly when `c·f=1` there is one merger, at `(3,2)` on tick 7. Every non-register bit restores, and no pulse remains. Setting `c=0` moves the reference one tick earlier: the same predicate is seen, all writes cease, and every site gets two separate visits. A single wrong state bit, timing, merger, probe or incomplete drain falsifies the contract. — [Update and balance checks](../../research/ca_routing/fabric.py#L112); [count identity, §2](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration).
- **Why it works for arbitrary finite width (hand derivation).** Put `α=−1` for true A and `3` otherwise, `β=0` for true B and `4` otherwise. At `(0,0)` the east/north labels are `(6,2)` for `u=0` and `(2,6)` for `u=1`. Propagating min/max through the remaining zero switches and the final 1 gives east departures from rows 0, 1, 2 of `(6,5,max(2,α,β))` for `u=0`, or `(5,6,max(2,α))` for `u=1`. The last label `F` equals 2 exactly when `f=1`. The reference has label `1+c` and goes north twice, reaching `(3,2)` at tick `6+c`; the gate event arrives there at `5+F`. Equality gives the predicted merger. — [Comparator direction and invariant, §3](../../journal/ca_program_reflect.md#3-how-six-pulses-restore-an-entire-program).
- **Borrow and timing.** Below the register each column sends its earlier label north and later one east. The upward labels at register bits `j≥1` are `L₁=5`, `L₂=6`, `Lⱼ=5+j` for `j≥3` when present: the lower rows pass on the sorted pair 5,6 and then the injected labels `8,9,…`. Each exceeds any incoming horizontal label at that bit. Normally two visits restore a bit and send one event east. A missing visit leaves one: old 1 sends east and becomes 0, ending the borrow; old 0 sends north and becomes 1, propagating the missing east event. This is a decrement with wrap. All labels are at most `W+3`; the largest rank is `W+1`, so the stated frame includes the last departure. Exact closure allows induction on consecutive frames without reloading the word. — [Local visit law and binary row identity](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration); [update](../../research/ca_routing/fabric.py#L135).
- **A later cell can use the memory.** For `n≥2`, `(4,2)` at tick `7+c` receives the first east event iff the old low bit is 1. For `1≤j<n−1`, the site immediately east of bit `j` at `6+j+Lⱼ` receives that last vertical label iff bit `j` of `M′` is **0**. These are in-flight events, before any host readback. The last bit's east exit needs a receiver or an extra column for an interior tap. For example with `n=2,u=0,c=1,M=0`, a first `11` leaves 3; a first `10` leaves 0. A common next `00` gives different traffic at `(4,2)` on tick 8. — [Derivation from departure before flip](../../research/ca_routing/fabric.py#L124); [test below using `Frame`](../../research/ca_routing/fabric.py#L103).
- **Executed result.** I exhaustively checked widths `n=1…8`, every initial word and all 16 tuples `(u,A,B,c)`: `16·(2¹+…+2⁸)=8,160` transitions, including the early-reference negative control. All assertions below passed. I also checked the state, merger criterion and arrival labels by accumulating absolute arrivals in coordinate order, coalescing equal times at a site before alternation. The general argument above is separate from these finite tests. I did not extend or rerun the Lean proofs. — [CPU implementation and result fields](../../research/ca_routing/fabric.py#L95); [scope of the existing Lean proofs](../../research/ca_routing/Routing.lean#L146).

```python
# Run in research/ca_routing with python3 -B -S, assertions enabled.
from itertools import product
from fabric import Frame, Grid

def check(n, m, u, a, b, c):
    w = n + 3
    k = 2*w + 2                    # (2,2) in the wider rectangle
    ev = [0]*(2*w+6)
    for t,x,y in [(0 if a else 4,1,0), (1 if b else 5,0,1), (2,0,0),
                  (6,0,0), (7,2,0), (9,0,2), (4+c,3,0)] + [
                  (2*x+4,x,0) for x in range(4,w)]:
        ev[t] |= 1 << (x+w*y)
    taps = [(6,k)]
    if n > 1:
        taps.append((7+c,k+2))
    for j in range(1,n-1):
        label = 4+j if j <= 2 else 5+j
        taps.append((6+j+label,k+2+j))
    def enc(r):
        return u | ((1+2*r) << k)
    r = Frame(Grid(w,3),tuple(ev),tuple(taps)).run(enc(m), balanced=not c)
    f = a & (u | b)
    fire = c & f
    after = (m-fire) % (1 << n)
    assert r.state == enc(after)
    assert r.mergers == (((7,1 << (k+1)),) if fire else ())
    assert r.answer & 1 == f
    if n > 1:
        assert (r.answer >> 1) & 1 == m & 1
    for j in range(1,n-1):
        assert ((r.answer >> (1+j)) & 1) == 1-((after >> j) & 1)

count = 0
for n in range(1,9):
    for m in range(1 << n):
        for u,a,b,c in product((0,1), repeat=4):
            check(n,m,u,a,b,c)
            count += 1
assert count == 8160
```

### Gaps

- **Strong counterargument to generalizing the result.** The consumer recognizes a particular coincidence. The decrement uses fixed auxiliary traffic, a prepared field and a scheduled clock. Its low bit can influence later eastbound traffic but cannot change the upstream selector. No general output-to-input converter, arbitrary gate cascade, autonomous pulse source or instruction fetch follows. The observer is dispensable for the write; the scheduled source remains essential. — [Rule and host boundary](../../research/ca_routing/README.md#interpretation-and-limits); [comparison with reusable block requirements](https://hal.science/hal-01472161/document#page=14).

## What exact requirements for recurrence, crossing, fanout and usable memory should be tested before scaling?

### Takeaway

First fix what the **receiving cell** must do with the event. The open rule permits reusable conditional counting, but a fixed drained schedule cannot blindly clear unknown memory, and a balanced single-threshold interface cannot supply unrestricted crossing or duplication. — [Local rule](../../research/ca_routing/fabric.py#L112); [comparison and visit laws](../../journal/ca_program_reflect.md#3-how-six-pulses-restore-an-entire-program); [wiring and reuse requirements](https://hal.science/hal-01472161/document#page=13).

### Cited Findings

- The existing tests explicitly check the missing visit: after an isolated merger, supplying one isolated pulse at its site after drain restores the balanced field. They also check all 512 trigger destinations and count states by return time. That diagnostic accesses an internal site; it is useful as a causal intervention and is separate from a boundary-only protocol. — [`test_controlled_merger`](../../research/ca_routing/test_fabric.py#L132); [§4](../../journal/ca_program_reflect.md#4-changing-an-operation-while-computing).
- A logical fork, a carrier source and a crossover have different contracts. The spiral-rule paper shows explicit multiplication collisions. Margenstern's roundabout handles a single locomotive using internal duplication and selection. Goles et al. implement crossing with a dynamical monotone circuit and delays. These constructions specify allowed traffic and extra resources. — [Adamatzky & Wuensche, §5, Figs. 13–14](https://content.wolfram.com/sites/13/2023/02/16-4-1.pdf#page=13); [Margenstern, §2.2 roundabout, §2.3 Figs. 5–8 and §3.4 Tables 23–25](https://arxiv.org/html/1605.09518v1); [Goles et al., Theorem 4 and Fig. 1](https://hal.science/hal-01472161/document#page=11).

### Inferences

#### A memory restriction that survives mergers

- **Derived here for fixed histories.** Start settled. Fix an input history independent of the hidden field, valid on every state under consideration, and run through drain. At site `i`, the parity of occupied ticks depends only on injections and initial bits at strict predecessors. Even a merger is determined before the destination bit is used. Consequently the settled map has triangular form `b′ᵢ = bᵢ XOR fᵢ(b_strict_predecessors)`. In increasing rank order recover each old bit from the new bit and the already recovered predecessors. Thus the map is injective on its valid domain and a permutation when total. This concerns the **settled switch field**; OR still loses pulse multiplicity. — [Basis: `Frame.run`, lines 112–148](../../research/ca_routing/fabric.py#L112); [local rank/count proof for comparison](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration).
- **Period bound.** Repeat the same total history `T`. Rank 0 restores after two repetitions. If all lower ranks restore after `K`, the next rank undergoes the same XOR mask in each successive block of `K` runs and therefore restores after `2K`. Hence `T^(2^(w+h−1))` is the identity. The bound also applies on a closed valid code where the histories can be repeated indefinitely. Any deterministic logical quotient respecting that code inherits the identity, including a code with redundant representatives. — [Derivation from update dependencies](../../research/ca_routing/README.md#the-nine-cell-experiment); [specific 3×3 `fourthPower`](../../research/ca_routing/Routing.lean#L156).
- **Implications.** No fixed blind reset of two distinct unknown full fields, no three-cycle under one repeated symbol, and no many-to-one logical update on a closed reusable finite code. In particular Morita's `a1` example above fails this test even if its outputs are observed and discarded. Known-state programming, selecting a later input from an observation, consuming fresh workspace outside a closed code, or adding return connections changes the premises. A data-controlled permutation such as the decrement passes. — [Morita, Table 2](https://arxiv.org/pdf/1309.1264#page=4); [known-state loader](../../research/ca_routing/fabric.py#L61).
- **CPU cross-check.** For each of the twelve `(late_b,A,B)` choices I enumerated `dest[w]=gate(A,B,late_b=late_b).run(w).state` for `w=0…511`, removed successive orbits and asserted each returned to its start. Counts below are **cycles**, so a four-cycle accounts for four words. No claim that the general bound is tight. — [Generator](../../research/ca_routing/fabric.py#L151); [local tests for `late_b=4` count *words* by period](../../research/ca_routing/test_fabric.py#L132).

| `late_b` | Symbol(s), each separately | Fixed points | 2-cycles | 4-cycles |
|---|---|---:|---:|---:|
| 4 | `00` | 296 | 12 | 48 |
| 4 | `10,01,11` | 512 | 0 | 0 |
| 5 | all four | 512 | 0 | 0 |
| 6 | `00,10` | 416 | 16 | 16 |
| 6 | `01,11` | 512 | 0 | 0 |

#### Why a particular wiring specification fails at every size

- **Domain.** Assume a balanced two-visit rectangle with fixed switch settings, one event per edge, a common threshold `P`, and one independent input edge per Boolean variable encoded by `λ<P`. Other inputs are fixed. At that threshold every site is `(OR,AND)` or `(AND,OR)`. Both outputs are monotone and their sum equals the input sum. This is a statement about a single threshold; equality to a probe uses more information. — [Moltar, §§3 and 5](../../journal/ca_program_reflect.md#5-a-connected-arithmetic-circuit-of-arbitrary-finite-width); [Lean `compareCuts`, `twoVisits`](../../research/ca_routing/Routing.lean#L208).
- **Fanout.** With all other inputs fixed, changing one incoming early bit from 0 to 1 can only increase downstream bits, and increases the total on any complete advancing cut by exactly one. Two independent outgoing copies would require at least two increases. More generally sorting a pair of bits does not increase Hamming distance: sorted pairs differ by the absolute difference of their counts. Thus even one complementary pair cannot become two complete complementary pairs on the same cut at the same threshold with identical ancillas. A single exact probe label also cannot leave on two edges in a balanced run. This leaves open sequential use, multiple markers, a different code or stateful unbalanced traffic. — [Basis: min/max and one departure per edge](../../journal/ca_program_reflect.md#3-how-six-pulses-restore-an-entire-program); [comparison: explicit fanout resources, Fig. 6](https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/fredkin_toffoli82.pdf#page=9).
- **Crossing, derived here.** Relative to `00`, each of `10` and `01` carries one extra early bit across every complete cut, tracing a single path. If these paths first meet at a comparator on different inputs, both baseline inputs there are 0. Either extra bit then leaves by the OR output. Everywhere else on that cut both runs agree with the baseline. From there the two threshold configurations are identical and can never route the two values to distinct requested outputs. But a south-to-north path and a west-to-east path with alternating boundary endpoints must meet in a planar rectangle. Hence the zero crossing count above extends to this **specific** single-threshold encoding at every size. The delayed dynamical crossing of Goles et al. has different hypotheses. — [Comparator identity](../../research/ca_routing/Routing.lean#L208); [dynamical crossing, Theorem 4](https://hal.science/hal-01472161/document#page=11).

#### Proposed acceptance tests

1. **Recurrence.** For autonomous activity, remove all injections after initialization, log both fields and demand a later nonempty return to a specified control port that causes another internal operation. The exact open rectangle must fail by `w+h−1` updates; check for wrap, omitted drain or hidden injection if it passes. For *driven* state recurrence, precommit the entire source train, repeat a frame, verify the period and show two histories yield different traffic under an identical next frame. A moving-front claim needs instead a specified displacement, per-step decoding invariant and supply of fresh space. — [Drain statement](../../research/ca_routing/README.md#interpretation-and-limits); [diagonal construction, Fig. 4](https://hal.science/hal-01472161/document#page=21).
2. **Crossing.** Specify rails, which side goes to which opposite side, the permitted pulse phases including simultaneous ones, and fixed latency. Test `00,10,01,11` and all 16 adjacent pairs of those symbols. Attach two actual receiving modules, account for every spare exit, and verify closure on all admitted internal states. A serialized one-vehicle crossing is valid for a serialized architecture. For independent streams it needs a scheduling proof. The common-threshold single-rail test is a negative control by the proof above. — [Fredkin & Toffoli, Fig. 15](https://www.cs.princeton.edu/courses/archive/fall06/cos576/papers/fredkin_toffoli82.pdf#page=16); [Goles et al., Definition 5](https://hal.science/hal-01472161/document#page=14).
3. **Fanout or an explicit serial substitute.** Require two downstream consumers to each accept the full declared code for both values and then accept the next transaction. Include constant streams, extra clock pulses, old-state dependence, waste and restoration in the ledger. Counting a probe twice supplies no second carrier. Alternatively, give one token a route through successive users and verify the return path and bit preservation. — [Margolus, Figs. 5–9](https://arxiv.org/pdf/0806.0127#page=8); [Morita's no-fanout circuit, §§2.2 and 3](https://www.cs.auckland.ac.nz/~cristian/UMCreadings/revcomputCA.pdf#page=3).
4. **Usable memory.** Require a read that leaves the claimed code intact, an independently testable write operation with its exact contract (toggle, decrement, assign or reset), isolation of non-target bits, a later read on identical inputs, and a downstream branch caused by that read. Include carry/borrow boundary cases, long idle gaps and repeated writes. For a positive control use the decrement above; for a negative control try to reset both unknown bit values with a single fixed drained history. Charge initialization separately. — [Railway bit, Fig. 2](https://arxiv.org/pdf/2102.04292#page=3); [known-state writing costs](../../journal/ca_program_reflect.md#2-a-limit-on-memory-and-a-way-to-write-every-configuration).
5. **Next falsifiable composition experiment, proposed, unrun.** Use a single rectangle with two independently programmed stages. Make the first select AND or A as above. Require the second to accept the first result and a fresh `D` and select AND or pass-through on those operands, producing `g=f AND (v OR D)` on the *same declared output code* as the first. Fix an operand/width-only boundary schedule before execution. Test all `2²` selector choices and `2³` input triples, then every pair of triples for each fixed program. Demand exact restoration, no residual pulses or unaccounted exits, and demonstrate a third identical receiver can consume the result. Disallow host sampling, cropping, internal injection and answer-dependent retiming. Reject a candidate on any trace mismatch; failure in one size or code does not exclude other designs. The serious alternative explanation is that the downstream site merely sees a special label-2 coincidence, with no way to reproduce the full input code. The existing carry proves that a restricted interface can compose; the exit counts show why probe-level truth tables cannot resolve this test. — [Existing cascade proof](../../journal/ca_program_reflect.md#5-a-connected-arithmetic-circuit-of-arbitrary-finite-width); [formal block closure, Definition 5](https://hal.science/hal-01472161/document#page=14).

### Gaps

- Finite adjacent-pair tests find counterexamples. A proof for every stream still requires a closed state invariant or exhaustive verification over the reachable boundary states. The new checks were standard-library CPU runs against the local Python implementation. No phone, hardware-feedback, timing-tolerance or performance experiment was made; the new bounds and construction are hand arguments, not additions to the Lean development. — [Example of the required induction, `oneFrame` and `streams`](../../research/ca_routing/Routing.lean#L173); [hardware scope](../../research/ca_routing/README.md#interpretation-and-limits).
- **Source access.** The [publisher page for Goles et al.](https://www.sciencedirect.com/science/article/pii/S0022000017301198) was unavailable to direct fetch; I read the [authors' HAL v2 manuscript](https://hal.science/hal-01472161/document) and use its PDF page and proposition numbers. [Ollinger's Cu webpage](https://www.univ-orleans.fr/lifo/membres/Nicolas.Ollinger/copper) returned 404 on direct retrieval. I make no construction claim from it. I used [Ollinger's proceedings paper](https://arxiv.org/pdf/0906.3213) for definitions. Preprints, author manuscripts, published papers, informal descriptions, repository proofs and the original checks above should be attributed separately.
