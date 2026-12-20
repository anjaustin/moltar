# When the same grid reads, writes and computes

**December 19, 2026 · [Run the experiments](../research/ca_routing/README.md) · [Lean proofs](../research/ca_routing/Routing.lean)**

A nine-cell grid can change which Boolean function it performs as a consequence of processing ordinary data. Four setup pulses reach AND from blank. Under one fixed encoding, `00` advances AND → NOR → NAND → OR → AND, after returning the current answer. Every other pair preserves the operation. The same site at the same tick supplies every answer. Lean checks every finite input stream from these four states.

The decisive variable is **arrival time**. A switch visited twice compares arrival times and restores itself. This supports all 16 two-input Boolean functions in a reusable frame. If the two incoming pulses coincide, OR merges them. The resulting missing visit can write persistent state. Without mergers, the final field depends only on counts, so the order of isolated inputs is lost.

The state that matters to a future observer depends on the permitted inputs. Ordinary reads distinguish 16 classes among 512 settled patterns. Allowing the two additional timing choices distinguishes 72. Neither a picture of the bits nor the current truth table is a complete description of the machine's observable capabilities.

The same rule also composes. Repeated `3×5` patterns pass a carry directly into the next slice. A placement argument and the checked addition induction cover arbitrary finite widths. The convolution reference replay includes a 17-bit example. This particular word circuit restores its program; the changing operation was demonstrated on the nine-cell circuit.

**Scope.** The proofs and measurements concern a mathematical machine and CPU models. External timing, finite area, programming cost and feedback remain explicit. Nothing here establishes intelligence, learning, general-purpose execution or device acceleration. A further experiment would need to show that a retained change improves a specified task under previously unseen inputs. The demonstrated four-mode cycle supplies a deterministic control for such a comparison.

## Research record

1. [Initial questions](ca_program_raw.md)
2. [Dependencies and failure conditions](ca_program_nodes.md)
3. [Proof: count conservation, restoration, state change and composition](ca_program_reflect.md)
4. [Counterexamples, tests and arithmetic replay](ca_program_turbo.md)
