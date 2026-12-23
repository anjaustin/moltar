# Does selecting the matching timetable label fix the clock?

**RAW.** At the letter step, block 8 head 12's largest score was on
the echoed bus in all 64 intact runs. All 12 errors had their maximum
on the second route mention. The same was true of eight successful
answers. The head ranked the correct timetable letter above the other
one on all 64. These are [exposed observations](MENTIONS.md).

**NODES.** Use the original 64 prompts, the 100 early transfer prompts
and all 400 order prompts. Preserve the actual unconstrained output
through the letter (with or without `Bus`). For this single head and
step, replace the attention output with the stored value at the more
highly scored of the two timetable letters. Break ties by earlier
position. Select without the required time or an answer key. Controls:
lower-scoring timetable letter, matching and other route letter when
present, question letter, global maximum, and restored original output.
No change to the query, keys, values, checkpoint, prompt order or
following steps. This is a host-only internal diagnostic on exposed
cases. It is not a chat feature.

**REFLECT.** Require each natural sample through EOG to match the
existing raw tokens. Compare restored and uninterrupted runs, two
sanitizer questions, and the stored scores for the original letter
reads. Check all label preferences and position maxima independently.
For continuations with the same prefix through the decision, also
measure the two numeral logits and block 14's relative attention to
the two numerals at its selected head. Keep every off-form continuation.

**SYNTHESIZE.** Score complete answers with the earlier sentence grammar;
do not give credit for a correct opening followed by more text. A repair
must fix all errors without damaging correct responses in each set and
on both sides of every timetable pair. Compare natural answers with the
fixed higher-scoring label intervention across all four modes. A
behavioral change would establish a causal effect of this output. It
would not establish that reading a bus mention alone supplies its time.
