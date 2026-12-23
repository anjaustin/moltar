# Where does block 8 carry the feedback?

**RAW.** With one question fixed, changing only the letter fed to the
decoder changed the first clock on 46 of the 64 prompts. Swapping all
16 block 8 attention outputs just on the steps *before* the choice moved
90 of 92 directions to the opposite feedback's first clock. It disturbed
none of the 36 directions with the same clock. This is a selection on
the [previous observations](READOUT.md).

**NODES.** Fix this single block. For each of the 64 prompts and both
directions, exchange its pre-projection attention outputs separately as it
consumes each token: the bus letter, ` leaves`, ` at`, and, for minutes,
the space and the common hour. Never substitute at the actual choice.
Test each step and its complement. Then take each of 16 individual heads
and its complement over the whole pre-choice interval. No editing once
a prefix diverges.

**REFLECT.** Require bit-identical first two sanitizer cases, all 128
unaltered feedback continuations and logits, and exact replication of
all 128 whole-block pre-choice interventions. Compare letters and steps
before any claim about a single head. Use both fields and all cases.

**SYNTHESIZE.** Count transfer of first clocks in both directions and of
entire suffixes, and changes to invariant clocks separately. An exclusive
route for the clock effect would need complete transfer, no damage and
no comparable effect on its complement. False-feedback continuations
remain interventions, including when they are grammatically fluent.
