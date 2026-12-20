# Separation: claims and dependencies

## Observations to preserve

1. The cited design separates classifier scores from a bias applied to subsequent hidden-state updates. A score, a hidden representation and a measurement of accuracy have different data paths.
2. In the grid, activity moves only up or right. At a given site the next arrival cannot be affected by that site's own choice of exit or by any site strictly downstream.
3. The external experimenter can still route information around this restriction by changing the clock, selected detector, input schedule or initial reader switches.
4. Two distinct visits restore a bit. A coincidence at the right place can change persistent state by removing a visit.
5. Every fixed, legal, fully drained schedule maps distinct settled fields to distinct settled fields. On a finite closed set, repetition is periodic. [Derivation](ca_program_reflect.md) · [Fixed-schedule argument](../research_notes/Computing%20with%20cellular%20routing/cellular.md#L223-L227)

## Tests

6. **Read independently** (1–3). Change downstream memory through its whole range and hold the input and sensor fixed. Require a useful, correct reading. Include a detector at the wrong time and an upstream intervention.
7. **Compare internally** (2, 4, 6). The first observation must reach a comparator through the normal wiring. A single tap must report disagreement. No external comparison can select the next drive.
8. **Retain a consequence** (4, 7). Keep the upstream reading intact, divert the downstream write and then remove all observers. Check each final switch, the absence of residual traffic and an independent later response.
9. **Check the origin of the prior** (3, 5, 7). Provide an enrollment from one specified initial field and a counterexample to reusing enrollment as an unconditional overwrite.
10. **Measure the policy** (5, 8, 9). Predict before sampling. Score stable and switching sequences against the enrolled reference and last-observation baselines. An improvement on the first repetition can coexist with a return to the original error.

The two main tensions are upstream isolation versus useful downstream interaction (6–8), and recording a disagreement versus actually correcting a forecast (8–10).
