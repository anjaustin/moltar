# Follow-up: what does the extraction edit change first?

This is a post hoc diagnostic. The [original design](PROTOCOL.md) and
grades stay fixed. The frozen model's continuation scores suggested that
the distinction between starting a clock time and choosing the correct
clock time was worth checking directly. Use the exact same five fits,
four edit strengths and questions as the scaling comparison. No new
training, prompt changes, outcome selection or decision threshold.

On each supported departure, the three hours are distinct single tokens
and the two fallback labels begin with different tokens (`UN` and `CON`).
Check the actual first greedy token against the saved answer. Separately
measure:

* how often the first token is `CON`, any of the three printed hours, or
  the correct hour;
* how often the correct hour scores strictly above the other two hours
  when all other vocabulary items are excluded **for analysis only**;
* both members right under this three-hour comparison and the median
  paired contrast against the swapped hour, in natural log units;
* the median log ratio of total probability of the three printed hours
  to the probability of `CON`. Compute the within-prompt change from
  simultaneous zero first, then take its median over prompts.

Report every seed, separating full and plain questions. A change in the
relative odds of starting an answer is distinct from a change in which
hour wins among the available times. Neither is a complete reply.
