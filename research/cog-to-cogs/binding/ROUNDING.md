# Record the rotation inputs before the in-place write

**RAW.** The [first arithmetic diagnostic](PHASE.md) stopped at the
host sanitizer comparison, before device access. All model tensors and
all four complete vocabulary arrays matched. The independently computed
angle table differed at 16 cosine and 29 sine entries. `nm` showed the
optimized observer used Darwin's paired sine and cosine call; the
sanitizer observer called the two functions separately. Also, every
supposed rotation input equalled its output. The callback read the old
storage after the in-place operation. Neither observation identifies the
arithmetic the model used.

**NODES.** Keep all three first-run files with their original checksums.
The [revision](rounding.py) builds the same probe with two explicit
changes. Capture normalized head vectors after multiplication by the
learned scales and before rotation. Use the paired trigonometric call in
both Darwin observers. Keep Android's original calls. Retain the
previous intervention plan, model, CPUs, natural completion, sanitizer
comparison and complete vocabulary comparisons.

**REFLECT.** Compare the two host recordings with their predecessors
except for the changed fields. For each half of the rotation test the
three possibilities: both products rounded before addition, or just
one of them rounded before a fused addition. Reconstruct from the
recorded inputs and angle tables, including the earlier separate
sine and cosine results. Distinguish bit equality from agreement after
conversion to binary16. Compare the exact tile arithmetic at row 71,
and the direct exchange of every unequal output coordinate within
each changed activation block. The latter experiments change the real
attention output before its native projection.

**SYNTHESIZE.** Apply all criteria from the first protocol. Attribute a
calculation to a recorded input difference only when its reconstructed
output matches the observed values. Report any failure to reconstruct.
The per-block eight-bit encoding here is an independent comparison;
the native projection may pack its inputs differently.
