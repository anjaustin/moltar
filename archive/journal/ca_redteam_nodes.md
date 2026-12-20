# Red team: dependency map

[Scope](ca_redteam_raw.md) · [Tests and decision rules](ca_redteam_reflect.md)

## Observations

1. The exclusion rule can remove the true pin. The visit law has no term for truth.
2. The original interleaved workload consumes intermediate answers; recovery observes a checkpoint after two whole calibrations. **Dependency on 1:** final correctness need not cover the earlier deadline.
3. The fourth lesson checks parity. A valid word and an invalid word convey different information. A discrepancy between two valid words leaves a different ambiguity.
4. The majority theorem assumes the voting machinery works. **Tension with 3:** a shared voter can carry a physical fault across otherwise independent decisions.
5. A written record can remain still while a separate working switch moves. Old observations reach the voter through delayed copies. Protection and influence require separate measurements.
6. Both original native files cycle through consecutive query bytes and two different executables. The order of methods repeats even when the order within a layout pair changes.
7. The “fixed scan” loads a table and interprets each connection. Its wiring is entirely known when the binary is built. **Tension with 6:** a better implementation can reverse the choice of executor without changing the wiring.
8. A visit includes toggling a sink that has no outgoing route. It has a logical cost even when a compiler can remove the effect.

## Challenges

9. Enumerate admissible truths at each release point. Replay corrupt lessons and attack the delayed links separately. Cross-check old and fresh fields on every tick (1–5).
10. Use one executable, both orders, independent permutations of a complete sweep and a restricted stream with tied query counts. Compare an implementation with fixed wiring compiled into the query path (6–8).
11. Pin the old bytes and independently verify the new observations. Preserve all panels and label any tested policy that relies on information absent from the existing output (2, 3, 6).
