# Can a switch learn when to let the next observation change its answer?

## RAW

On WikiText-2, [Order](../wikitext/redteam/README.md) scored 31,293
nonblank hits, frequency 34,290. No training event could change the
Order policy. The [nine-switch controller](../write-control/README.md)
can change the effect of a later pulse without changing the readout.
Neither result establishes that this is useful on language.

## NODES

Train from blank on the pinned raw training rows in order. Relearn the
existing byte separator on train only. The two input histories are the
observations and the forecasts committed **before** those observations.
Reset both at every row. Only actual outcomes can train either path.

1. Start with one address per latest input. At an address preserve its
   most frequent observed successor (first observed wins ties). When two
   outcomes disagree, distinguish their histories by one more previous
   input. Redistribute the earlier observations into the new addresses;
   never issue retroactive prediction credit. Repeat as needed until the
   history differs or the row boundary is reached.
2. A specialist competes against the answer inherited from its shorter
   history. The two paths then compete at their joint input address.
   Each competition uses a blank nine-switch board, initially favoring
   the inherited answer (observations at the joint address). If only one
   proposal exists, it passes through. The original frequency prediction
   remains separately observable.
3. When just one of two present proposals proves correct, send `D`. If
   the board was open, retain a successful change or undo an unnecessary
   change and protect the correct choice. If protected, a loss opens it
   for the *next* contest. Neither a tie nor two wrong predictions can
   assign credit to a route. Both count as observations for discovery.
4. Train a separate control from blank on exactly the same stream,
   silencing only the launch of the susceptibility controller. Retain
   ordinary writes, undo pulses and all other circuitry. Each run feeds
   back its own predictions. Compare the complete trajectories; differences
   include their downstream consequences.

## REFLECT

The split rule, available inputs, comparison, timing, pulse program and
initial preference are supplied. The fabric learns the distinctions,
choices and susceptibility at individual addresses. It does not invent
the pulse program. The host simulates sparse addressed storage and
schedules the circuits. Count both successful and harmful changes. A
total gain over the previous architecture cannot by itself establish a
benefit from the controller.

## SYNTHESIZE

One pass on every official training row, no fitted parameters from
validation, no selection between checkpoints. Freeze both before scoring.
Use the [original](../wikitext/predict.py) next-unit groups and all
[eight-word prompts](../wikitext/redteam/capture.py) on validation.
Compare paired gains and losses against Order, frequency and the control.
Report the nonblank result first. Preserve every failure, completion
status, exact suffix and response. No token cap, forced END, sampling,
loop penalty or evaluation writes. Stop on END, missing answer or exact
repeat of the full state needed to predict the future. Keep test reserved.
