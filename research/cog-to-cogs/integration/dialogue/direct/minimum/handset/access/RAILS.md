# What did the retained history contribute?

## RAW

This is an offline follow-up to the [two-view capture](views.json).
The split scored 90 in the known example. In the next 25 lessons its
total equaled the lexical-only intervention's total. Preserve every
lesson and compare against the corresponding reader with history reset.
Use the same prompt tape, phone checkpoints, first-turn checks, END,
tie rule and frozen scoring. Do not fit any weights.

## NODES

Implement the split independently using the archived one-bit adder and
selector. Compute current evidence by voting into an empty vector in the
existing passage. Compare full reply files against all 26 phone runs.
Cross earlier question evidence on/off with earlier generated reply
evidence on/off; always include the current question. Keep the real turn
and previous selection in these four runs. Also use a full reset, and a
split read at each original state that feeds back only the original answer.

## REFLECT

With one isolated lesson, private reply evidence was zero for all
training candidates. Its own fields 12 and 17 cannot carry a contrast.
It can influence the compact reader only through lexical selection.
When the lexical contrast is zero, adding or removing private reply
evidence must preserve every answer by induction from the first turn.
Also, at fixed turn the only nonzero prior-dependent weights were
trained at absent prior, so substituting a different real prior cannot
by itself change a score. Check these conditions in all models.

## SYNTHESIZE

Compare full history against each control, and distinguish direct
changes from the effects of writing earlier changed answers. Report
the primary case and the next 25 separately. Counts across lessons
repeat the same validation prompts. Keep all logs before scoring and
retain gains, losses, ties, cycles and whole-conversation results.
