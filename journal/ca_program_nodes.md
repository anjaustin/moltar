# Testable dependencies

## Observations

1. The [cell rule](ca_routing_reflect.md) has a stored bit and a transient bit. East and north each advance the coordinate sum by one.
2. Each departure toggles one bit. A cell visited twice sends one pulse each way.
3. Merging by OR loses one of two simultaneous arrivals. An input port can also be occupied during injection.
4. A pulse on a finite rectangle with open boundaries has a bounded lifetime. A settled switch field remains fixed without input.
5. In the measured arithmetic model a tick produces two output channels; rerunning it requires feedback from outside the model.

## Claims and dependencies

6. **Programming:** require a history from zero and a fixed readout. Depends on 1 and 4. Distinguish writing several ports from repeatedly driving just one.
7. **Reuse:** balance visits using 2. A collision in 3 can defeat that guarantee. Test the entire final state even when the reported answer passes.
8. **Composition:** encode a bit in arrival time so a downstream cell can consume it directly. Requires 1–3 and a fixed phase convention shared between stages.
9. **Scaling:** separate the proof for a repeated stage from the resource cost of reaching its programmed state. A lower bound on addresses requires distinct observable behavior.
10. **Attribution:** cross-check a pulse simulation against independently evaluated time order, Boolean truth tables, integer addition, and the unmodified CPU convolution reference in 5. No device claim follows from those checks.

The main unresolved dependency is between 7 and 8: restoration constrains the total traffic, yet a carry has to convey information onward. The tests must inspect *when* each edge fires.
