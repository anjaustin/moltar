# Integrated switching fabric: research decision and first comparison

**Decision.** Develop the language mechanisms as cooperating paths in
one switching fabric. Give them a common objective, the probability of
the observed continuation through END, and feedback specific to each
decision. Keep the working generator as the control. A connection earns
its place by improving the complete prediction when enabled.

## RAW — what the paths can share

MEM records external observations. GEN keeps the prompt, the optional
single opening forecast from MEM and its own growing key/value history.
The source of each key remains distinguishable. Generated words may
alter GEN's state. They provide no evidence that a prediction was true.
Keep the [separate rails](../meta-plasticity/document/rails/README.md).

The [set circuit](../sets/README.md) already changes attention as the
prefix grows. It proposes related units and forecasts whether any is due
now. The [formation study](../hierarchy/formation/README.md) found that
broad-first distinctions helped word choice relative to local-first
distinctions. Replacing corpus weights lost. An equal mixture helped
inside the proposed set and hurt outside. Restricting the intervention
to proposed members comes from that observation. It needs fresh evidence.

## NODES — responsibilities inside the fabric

1. **Memory** preserves observations and the distinctions needed to
   retrieve them. **Understanding** must establish what those distinctions
   imply. A retrieved co-occurrence alone establishes no semantic claim.
2. **Attention** uses the current prefix to select evidence. Broader
   relationships can influence local alternatives; each new unit can
   revise which broader relationship is active. The order in which
   distinctions are learned need not dictate the order of those updates.
3. **Timing** allocates probability to a proposal. **Selection** distributes
   that probability among its members. GEN makes one normalized draw,
   retaining the ordered, copy, spelling and END routes.
4. **Feedback** distinguishes a proposal that never materialized, one
   that arrived later, and an immediate hit with the wrong member favored.
   Commit each forecast before revealing the external observation. Resolve
   delayed outcomes at END against the proposal that was actually made.
   **Learning** changes the relevant future reads and writes.

The host may present observations, execute actions and score records.
Learning, routing, planning and correction belong in the switching
fabric. First check the mathematics on existing records. A proposed
mechanism must subsequently reproduce its decisions with switches before
it counts as a fabric capability.

## REFLECT — can timing tell selection when to trust broad evidence?

Use the same 407,928 training decisions and sealed observations as the
[separation calculation](../hierarchy/formation/SEPARATION.md). Keep
the row clock, frozen block readouts and candidate sets. No new training,
evaluation changes, validation or official test data.

For the eligible pool `E` and proposal `S`, let `u` be the original
fraction of corpus tickets in `S`, and `g` the recorded set rule's
probability for `S` (use `u` when either gate lacks experience).
Within `S`, let `t` and `b` be the normalized ticket and broad-first
word distributions. Keep `g` and all probabilities outside `S` fixed.

```text
z = g − u
a = (1 + λ z)/2
P(y | E) = g [(1 − a) t(y) + a b(y)]       for y in S
```

Compare `λ = +1` (trust the broad distribution more when the gates
raise membership), `0` (fixed half) and `−1` (reverse the message).
The sender uses only information available before the observation.
Membership always retains mass `g`; only the distribution within the
proposal can change. No search for a strength or direction.

For an observed member let `d = (b(y) − t(y))/(b(y) + t(y))`.
Its probability ratio against the fixed half is `1 + λ z d`. A
nonmember has ratio one. Bound the sign of `Σ z d` by integer division.
It is the derivative of the aggregate gain at zero times `ln(2)`.
The gain is concave. A nonpositive derivative rules out all positive
strengths of this particular connection on these observations.

## SYNTHESIZE — how to decide

Primary: bits saved by `+1` against `0` across all decisions. Report
the reverse, paired rows, the original set rule and contributions when
membership rose, fell or stayed unchanged. Check the previous totals
and independently evaluate the normalized mixtures. As an attribution
check, compare against giving every hit the same mean share of broad
evidence. This mean uses the realized hits; it is a retrospective
control, ineligible for use as an online forecast.

A gain over a fixed half could come from a change in the average share.
Require a gain over the mean-share control as well before attributing
benefit to the assignment of shares. Report failures and retain the
control. This check covers one message on the eligible corpus route.

For a subsequent circuit, isolate each new path, reproduce previous
behavior when disconnected and compare full continuation loss against
the strongest existing reader. Separately check natural completion,
repetition, prompt retention and role consistency in free generation.
Preserve the original prompts, failures, checkpoints and seeds. No
token cap, forced END, external reranking or repeated MEM overrides.
Keep production defaults and the frozen neural model unchanged.
