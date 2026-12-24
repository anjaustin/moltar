# Does one distinguishing sentence teach which prediction to keep?

Separate follow-up, designed **after** the [original scores](../results.json).
Lock the original exports and code, this file, the new experiment and
the new recording audit. Keep the first comparison unchanged. The new
examples are diagnostic; these are no longer blind tests.

**RAW.** `the pilot near the doctors often` and `the doctors near the
pilot often` left identical memory. The original learner halted on both.
The other 120 training sentences had ordinary distractors that never
controlled the verb on their own.

**NODES.** Freeze the vocabulary and associations after those 120 sentences.
At every choice point remember the earliest and most recent *predictive*
unit's suggested successor. Feed both direct and transferred suggestions
to the same latches. Every new unit updates all listening rows, even
before the eventual row is known. Use the most frequent successor on
empty registers. For competing suggestions allow two hypotheses at reset:
follow the first or follow the last. A later observed successor that
matches just one candidate vetoes the other. When candidates disagree
and both or neither hypothesis survives, withhold. Test shared vetoes
and vetoes local to a row. The experimenter supplies these hypotheses,
the reuse scheme and the extra memory. No subject tag, verb address,
position index, choice label or gold continuation enters inference.

**REFLECT.** Read all 120 original records again to calibrate the new
wiring; count discriminating transitions. Separately add no sentence,
one with two agreeing nouns, or one revealing either convention with
`the guard near the farmers often ...`. Supply two sentences to cross
the conventions independently for `often` and `usually`. Also contradict
the same lesson at the same address. Calibrate on complete raw sentences.
Use both original verb mappings and both training orders. Hold the same
learned policy fixed for the entire probe panel. Score complete endings
and pairs by construction against both possible rules, including the
opposite of the training choice. For a causal control exchange the first
and last registers at the prompt cut. Count regressions on every original
combination, distance, transfer and unseen-spelling probe. Use new
sentences with an intervening clause (`the doctors think the pilot near
the singers often ...` and the number reverse) to probe the limit of
these two candidates. The reporting verb is new.

**SYNTHESIZE.** Check the new gates in the original site simulator on
every binary input. Compare the state updates and decisions with scalar
sequence calculations. Check the full recording's hash before any
secondary analysis. Recount successor availability and gains/losses on
the English trials and legal commands on the first study independently
of the learner. The English reachability counts were inspected while
designing this follow-up. No new English or command fit. Require agreement
between both original interpreters. Keep observed and inferred limits
separate, including what follows from a supplied two-candidate choice.
