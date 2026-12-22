# Study 15: which slot controls the final language?

**RAW.** In the [two-name replays](../bedrock/README.md) every last language was the first language in the earlier answer. Exchanging those names changes both positions at once. Selecting the first named option and avoiding the second among the two source options make the same prediction.

**NODES.** Separate the first slot, second slot, presence in the source, order in the source and the condition. Distinguish a name winning from its score increasing while a different continuation wins.

**REFLECT.** Holding Welsh and English in the evidence, replace only the first slot by French or German. Literal repetition predicts the new language. Avoiding the second among source options predicts the original first language. Replace only the second slot instead: literal repetition predicts the original first. With both new names absent from the evidence, a new name winning cannot be attributed to choosing between the two supplied source names. These synthetic histories can contradict the reference. They test the conditional computation after a list; no claims about spontaneous generation or truth follow.

**SYNTHESIZE.** Freeze this design and software separately after sealing the earlier archive. Include all 16 tour cells from the crossed table and both parity orders. For each of those 32 settings replay the complete set of 12 ordered, unequal pairs of Welsh, English, French and German. Tokenization was checked before this lock. Require the 19-token history to match the old one except at the prescribed slots. Check the entire literal history tokenization for all 24 histories. Keep the exact system, question, evidence and earlier lengths. No sampling, training, output limit, or change to production.

Use the same pinned model and runtime, two CPU threads, 3,072 context positions, untouched paired layer observer and scalar projection program. Repeat all 64 earlier combinations as controls; require exact equality of all vectors and scores. Check the full projection on all 384 rows. Record all vocabulary winners, scores and ranks of the four names and top-two margins. Ranks break ties by lower token ID. For the two new names separately count:

* first-slot insertions: how often the inserted name, previous first, or another continuation wins; how often the inserted score rises and its margin over the previous first increases;
* second-slot insertions: the corresponding counts and changes of the new name's margin over the original first;
* with neither name supported, how often each source of the winning name occurs.

Also count winner changes with the source's first name, parity order in the history and date varied separately while holding the other inputs fixed. Use the two source-order comparisons separately: listing reversed with mapping preserved and assignments exchanged with listing preserved. Do not change either while studying a history slot. Report third-name cases split by whether the remaining supported name was first in the source. No frequencies outside this finite table. Stop after the 384 positions.
