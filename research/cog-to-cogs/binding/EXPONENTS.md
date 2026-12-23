# What remains when the positional rotations agree?

**RAW.** With the phone's [rotation table](TABLES.md) on both CPUs,
the coverage 55 answers still differ at sample 13. On the long science
answer the M4 follows the Motorola for 129 samples, then chooses 968
instead of 810. Keep those complete answers as the two endpoints for
each question. Freeze the two inputs, source, binaries, scorer, parent
records and table before inference.

**NODES.** Test the scalar exponential used by attention through the
first disagreement in each case. Record each argument and result when a
prompt tile changes its maximum and when a decoder head updates its
running sum or rescales a value. Include the initial zero contribution
from a maximum of negative infinity. Reconstruct the entire attention
output on the receiver from the current query, keys and values at each
such step. Use the CPU vector routine for the prompt softmax and keep
its result local. Compare all 1,024 reconstructed coordinates at every
attention layer with the native operation before editing any output.
Record the model's complete natural reply and all vocabulary scores at
the predeclared decision. Repeat both host arms under sanitizers.

**REFLECT.** Exchange only scalar function values, keyed by the exact
binary32 input. Recompute each subsequent read from the current run.
Keep the local exponential for any unlisted argument; count those
occurrences. Require zero missing arguments and exact reconstruction
of both the receiver calculation and the full donor sequence of
arguments and scalar results for a successful explanation. Count
changed binary32 and binary16 factors separately. Compare every
decision score and sample. Cease the scalar substitution after the
decision; keep the phone rotation table through EOG. This comparison
does not limit generation. It does not intervene in scores or samples.

**SYNTHESIZE.** Test both directions on both questions. Count full
replies separately from first divergent scores. A success identifies
a sufficient group of function results at fixed rotations. It cannot
identify a particular argument in that group or establish accuracy.
Keep the probes external to chat and the model runtime. Use the
original guarded phone runner, private staging, inventory and cleanup.
