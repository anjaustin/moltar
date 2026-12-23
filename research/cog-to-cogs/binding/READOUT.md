# From the echoed subject to the first clock

**RAW.** In the [crossed test](ECHO.md) of the 40 directions on which
different questions gave two correct and different clocks, changing
only decoder feedback changed the first clock 40 times. Only 23 complete
suffixes transferred. The other 17 continued past the first clock.

**NODES.** Compare the two feedback states for each of the 64 fixed
questions. Keep both endpoints, including all incorrect answers. Restore
the native state immediately before feeding back the letter. At each of
the six attention blocks save all 16 head outputs before projection when
consuming the letter, each subsequent token up to and including the one
that predicts the first different number. Cross feedback states within
each question in both directions. No editing of a token after feedback.

**REFLECT.** Transplant attention outputs from the other feedback run.
Try all blocks, early three, late three, each singleton, each complement.
Separate the choice step from all preceding steps and from the whole
interval. At block 14 alone also test the previously selected head and
its complement at the decision. Do not substitute an activation once
the generated prefix has diverged. Require the same controls through
EOG and both logits as in the crossed study; check a sanitizer pair.
Use no information from a different question's internal activations.

**SYNTHESIZE.** A pure attention path would reproduce the change when
we exchange all attention outputs in the interval. A pure non-attention
path would preserve the base under the same exchange. Test both using
first clock, later tokens and choice logits separately. Report every
case where the unaltered feedback endpoints pick the same number and
a substitution disturbs it. The experiment isolates the consequences
of an internal intervention, with no claim of improved answers.
