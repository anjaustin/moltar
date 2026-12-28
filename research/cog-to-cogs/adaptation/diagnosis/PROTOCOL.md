# Where does the transit answer fail?

Exploratory diagnosis of the [transit study](../fields/README.md). Freeze
this file, [questions](cases_transit.py), inherited hashes and input panels
before running them. No tuning, screening, model selection, extra training,
changes to old grades, use of reserves or deployment. Keep every result.

## Matched changes

24 fresh numerical blocks, RNG 475901. Exclude all previous transit keys.
Use both earlier wordings per block. Each supported task has 96 requests
per condition. In 12 blocks ask for two different routes using the same
facts. In the other 12, keep the requested route fixed and exchange the
route IDs on two lines, keeping the list of values in exactly the same
order. Balance target positions and use distinct hours, minutes and gates.
A position-only response cannot pass a changed pair. The route-copy
control deliberately has unchanged gold on ownership swaps.

* **Departure.** Primary contrast: remove the two refusal instructions
  on unambiguously answerable prompts, leaving the question and facts
  intact. Cross this with retaining only the relevant line (an oracle
  diagnostic). With all three lines test UNKNOWN alone, CONFLICT alone,
  reverse the two clauses, move rules before facts, swap only the question
  wording, add the model card's example system message, or add one worked
  example with unrelated numbers. On 48 missing, 48 ambiguous and 48
  contradictory controls check refusal and wrong fills under the full,
  reversed, rules-first, example and plain conditions. Plain omits the
  abstention request; measure its cost without treating it as disobedience.
* **JSON.** Compare full versus copying just the requested route,
  extracting the gate alone, or extracting the gate from the correct line
  alone. Remove null instructions, add an unrelated worked example, add
  the stock system message, or prefill the assistant response through
  `{"route":` or `{"route":<queried ID>,"gate":`. Count supplied prefix
  tokens within the 24-token cap and grade the finished record. The last
  intervention supplies the route from the question; neither supplies a
  gate. Check 48 missing and 48 conflicting cases on full, example and
  both prefills. Report validity separately from both facts being right.
* **Intent.** Swap desired and ignored goals. Use a balanced label menu.
  Compare plain with ignored clause first or last. With the ignored goal
  last, rotate menu by two positions, add the stock system message or
  quote the clauses. Report predictions following the ignored goal.
* **Unrelated monitor.** Ask for smaller and larger of the same two
  three-digit values; 48 requests. Never used for training.

## Generation and restricted scoring

Use the exact pinned M4 LFM2.5-350M BF16 checkpoint, tokenizer, user
template and 24-token greedy grade from the preceding study. No sampling
penalty. Separate prefix-assisted and unassisted outputs. Require EOS
and grade all outputs strictly with the inherited checker. Record whole
answers and both members correct. For the primary change, give a paired
95% percentile interval using 10,000 resamples (seed 53657) of the 24
whole blocks within query/ownership strata, preserving both wordings.
Other contrasts are descriptive. No claims beyond these synthetic inputs.

On full and plain departures, full JSON and intent with the ignored goal
last, separately score complete candidate continuations including EOS
under the frozen model by sum of raw log probabilities. Options in a
panel have identical token length. Compare all three times with and
without the two abstentions; compare the two canonical route-first JSON
objects with and without the null-gate record; compare all four intent
labels. Use full lists from the prompt, no gold filtering beyond the
specified diagnostic, count ties as failures. Measure each true vs swapped
answer margin in both directions. Also check the mean of the two margins
per pair: a fixed answer preference cancels. Restricted ranking gives
the model candidate values and formatting; never count it as generation.

## Does the edit help a simpler question?

Reconstruct the original four-way extraction fits for all five seeds.
Verify exact training steps, coefficient hashes and physical norms against
the sealed originals before use. With identical four-way batches compare
zero edit, the final direct vector scaled to one quarter (norm 0.15),
full direct (0.6) and protected (0.6). No refitting at a smaller norm.
Test full and plain supported departures plus ignored-last intent and
comparison. Require exact repeated zero controls. Report every seed and
median paired changes, gains and broken frozen successes. These are
diagnostic interventions, not a new progression test. Discard models
and fitted vectors after verification.
