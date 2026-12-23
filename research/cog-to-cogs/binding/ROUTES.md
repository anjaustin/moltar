# How does the other record change a clock answer?

**RAW.** Exploratory result from the 64 frozen decision replays: all 12
errors occurred when the requested bus came second in the route record
and first in the timetable. Exchanging only the route names at 53 and
60 or 61 fixed all 12. Changing the destinations alone fixed none. The
first-mentioned bus in the route record gets a shift toward the first
listed time on all 32 two-name exchanges. These are exposed observations.

**NODES.** Use both directions of those same exchanges in a separate
prefill experiment. Test whether the effect passes through the timetable
or reaches later reads directly. Partition the cache into A = 0–65
(through the end of the route record), B = 66–85 (through the timetable),
and C = 86–112 (rest of the prompt). Use the two natural caches to force
both A and B to either endpoint independently at every attention layer.
Allow C and all later generation to recompute. Also replace only A or
only B without fixing the other. Intervene after writing each layer's
keys and values and before its attention read. Keep convolution states
and the residual stream intact. Check the endpoint controls; a difference
would leave a path outside this partition.

**REFLECT.** For A and B separately, transplant keys alone, values
alone, both, each single layer and all except each layer. Also test only
the differing clock numerals' positions within B, including keys and
values independently. Test A split into bare bus labels and everything
else. No answer conditioning, no edited decoder steps, no truncation.
Compare all natural tokens and the exact two decision logits with the
first experiment. One sanitizer pair must reproduce the release record.

**SYNTHESIZE.** On changed natural pairs count both complete transfers
and bidirectional transfers. Also count damage on invariant directions.
For unchanged prefixes count score changes toward the time occupying
the requested bus's ordinal position in the donor route list. A full
explanation by a transplant requires all changed pairs and no damage.
The controlled effects may interact. A successful transplant in a
fixed context does not establish what happens in new language.
