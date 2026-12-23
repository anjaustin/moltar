# Which arithmetic difference changes the ribbon answer?

**RAW.** In the [residual exchange](RIBBON.md), the first unequal sum
was at block 5, row 71. This is the newline following the second
source. Exchanging that sum for all rows and the three common decoder
steps exchanged the two replies. This is one exposed case.

**NODES.** Run a new two-thread CPU diagnostic on each device, freezing
the code, inputs, libraries and executable identities first. Save the
first two prompt attention blocks (2 and 5): queries and keys before
and after the rotary transform, half-precision key and value caches,
attention outputs and the signed eight-bit activation blocks used for
comparison before projecting those outputs. Save the angles and
single-precision sine and cosine results. At row 71 reconstruct all 16
heads with the linked dot product, 16-key tiled softmax, running maximum,
tile rescaling and float accumulation. Measure mismatches against the
actual graph. Save both sets of intermediate results even on a mismatch.
Compare the first four vocabulary arrays and complete natural replies
against the earlier observations. Require sanitizer agreement on the host.

**REFLECT.** In a second pass on each receiver change only block 5 of
the prompt. Recompute all other operations and the entire generation.
Exchange the rotated queries, rotated keys, both, only the query
coordinates at row 71 that differ after conversion to half precision,
or only differing stored keys. Exchange the attention output of each
head separately at row 71, that entire row or every other row. Also
reconstruct the row on the receiver with just the other device's tile
rescaling factors, then with its softmax weights, or both. Include a
local reconstruction control and an unchanged write. Test each
32-coordinate output group at row 71 whose eight-bit representation
differs, and each single changed coordinate within those groups.

**SYNTHESIZE.** Compare natural samples through EOG, exact four-array
equality and winner changes separately. Report the earliest differing
representation, the first difference that survives rounding, and
which individual exchanges suffice in both directions. An intermediate
reconstruction must reproduce its own row bit for bit before attributing
the difference to its components. Treat other prompts and backends as
unresolved. Keep all changes outside chat and the pinned library.
