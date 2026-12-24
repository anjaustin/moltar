# Can an earlier observation change what a later signal means?

## RAW

The preceding WikiText learner made 39,531 correct nonblank predictions.
Its switches assigned no credit when both proposals missed. An earlier
distinction could become relevant after its last training visit, when
a shorter history changed its answer. During generation the reader also
copied its output into both input channels. The [small deterministic
study](../hidden-consequence/README.md) showed why histories agreeing now
may need different responses to a later input.

## NODES

Use the same raw training split, event order, learned separator and END
signal. Fit a fresh local learner. Its prediction made before each external
input is an independent expectation and remains the reference for credit.
No validation input can reach a training port. Two kinds of later evidence
can send reports back to earlier inputs:

* **Matching continuation.** For every observed path of at least three
  inputs, send all recorded outcomes back along its path. Two observations
  enable a future response. Compile the reports into forward transitions:
  receiving the first input activates a state; matching later inputs carry
  it to the response. Check whether the incoming proposal was ever supported
  on that path, including observations on which both earlier choices missed.
  If absent, allow a repeated alternative or a correction of a departure
  from the local frequency winner. Prefer the longest qualifying path;
  rank outcomes by path count, then support at the last input, then first
  appearance. Absence is weak evidence in language; measure the harm.
* **Across a gap.** A source input can prepare a response to a later probe
  in the same row, with at least one intervening input. Each distinct source
  contributes once per probe occurrence. Compare the previously leading
  response to the local prediction before teaching either the outcome.
  The nine-switch board belongs to the specific response. Preserve all
  counts, including joint errors. Retain a connection only when the leading
  response has support in multiple rows, wins more contests than it loses,
  beats the local hit count over those visits, and the board selects it.
  Prefer more wins, then fewer losses, then first activation. These states
  can persist across unmatched inputs. Only external observations launch them.

The gap response gets the first opportunity. Matching paths can review
that response too. All launch rules, comparison operations and wiring
are supplied. The addresses, responses, histories and switch states are
learned. The host executes sparse register accesses and the fixed clock.

## REFLECT

Disconnect the two delayed readouts separately and together at the same
checkpoint. The local expectation runs independently in all conditions.
Collect every decision before its target arrives. During free generation,
freeze external observations and their forecasts. Advance a private
hypothetical state through the learned transition graph. Keep projected
paths distinguishable from externally launched paths. The forecast bank
receives no generated symbols. Include all future-relevant state in exact
cycle detection. No length setting or forced termination.

## SYNTHESIZE

The primary comparison is both paths against both disconnected. Keep the
previous checkpoint and recordings as a separate reference. Use all 3,760
official validation rows and all original eight-word prompts. Report paired
gains and losses, effects after intervening events, natural ends, cycles,
exact continuations, repeated endings, costs and provenance. Look for real
histories with the same immediate prediction and a shared continuation
where a later response depends on an earlier distinction. Do not select
the best arm or adjust the rule after scoring. Keep official test reserved.
