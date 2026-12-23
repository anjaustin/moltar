# What does one repeated letter do?

**RAW.** The shared keys at block 5 had a large effect on the two
original panels. Those experiments exchanged both route letters at
once. From the [repetition panel](REPETITION.md) take all 800 full-length
inputs, with all nine conditions still awaiting combined scoring. Use
the same prompt tokens and require the earlier natural answers. The
two positions in the route list always hold single tokens. The four
versions at fixed order are AB, AX, YB, YX, where X and Y do not name
either bus in the timetable.

**NODES.** Freeze the 50 completed host batches, all inputs, source,
host build, controls and scoring before this intervention. At each
order and timetable, cross AB with YB, AX with YX, AB with AX, and
YB with YX, in both directions. The two texts in each comparison
differ in precisely **one** earlier name. Use the recorded key at
that position in block 5, key head 1, from the opposite input. Change
only those 64 half-precision coordinates in the native cache. Restore
attention outputs through the end of the route record, so only later
positions can read the new key. Check the other 14 query heads on
the whole prompt and the prefix keys and values at later layers.
Recompute the entire response to EOG, with an empty control required
to match all natural vocabulary scores. Repeat one complete group
under sanitizers.

**REFLECT.** Record queries of heads 2 and 3 at both timetable names
and at the question's bus letter, plus both route keys. On these saved
vectors compare both candidate keys for the very same route position,
using the CPU half-precision dot product scaled by 1/8. For each
prompt and each route position, measure how much substituting a
timetable name for an unrelated name raises that position's score
when the query names it, minus the analogous rise when the timetable
labels have switched and the query at that same position now names
the other bus. Keep the route fixed for the two queries. Count by
head, position and which name is repeated. This contrast separates
name sensitivity from a fixed preference for an earlier position.
It measures a local score before softmax.

**SYNTHESIZE.** The question is held fixed. Count all transfers of
changed full texts, pairs, invariant violations, factual gains and
losses, separately for changing A and B. Report same-prefix choice
margin changes and the effect of removing a name from AB and BA.
All 800 × two directions of intervention count, including answers
outside the accepted wording. An exact local association need not
produce the right time. Any miss rules out the single key as a full
explanation of these text changes. The arm may not be used to check
an answer. This is a host-only causal probe.
