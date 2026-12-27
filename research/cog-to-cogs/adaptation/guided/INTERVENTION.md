# Secondary intervention: which way does the probability move?

This additional diagnostic was specified after the structural measurements
and before examining evaluation scores. It cannot change the protocol,
maps, optimization, grading or progression decision. Use the same original
BF16 weights and no trained coefficients.

For each of the 40 locked maps `Q`, project the **mean profile gradient**
of the joint gold integer and EOS log probability onto its columns. Apply
that one direction to every optimization example. Use the same direction
regardless of the example, label or whether the model answered correctly.
Measure both signs with global weight norm 0.05 and compare with zero, in
the same batch shape. Cache identical interventions across seeds. No
development, transfer or retention examples are used.

Compare the actual average log probability change in nats, the change
predicted by the distinct optimization rows' gradients, and the midpoint
of the two signed changes (departure from local linearity). Include each
family and both random controls. These are teacher-forced local effects
on the optimization distribution. The training examples' gradients were
already inspected for the main projection diagnostic. No hypothesis test
or assertion of independent replication applies to this measurement.
