# Learn the consequences of listening to a memory

## RAW

The [first delayed learner](../PLAN.md) made 58,631 gains and 81,940
losses when its gap proposal disagreed with the local prediction during
training. Individual connections won their own contests before becoming
eligible. A winner among many such connections often displaced a better
answer. Its sealed run, including the validation regression, stays separate.

## NODES

Train a new selection circuit from blank. Use the previous run's
**pre-outcome** local forecasts and gap proposals in original training
order. Rebuild the observation bank online. No learned routing decisions
or counts for a later time are available when choosing. Starting from the
local prediction, offer these proposals in order:

1. Successors at matching observation addresses, shortest to longest
   starting at two inputs. Even a unanimous two-input history can matter.
2. The winning carried proposal from the first learner, if present.
3. A response from working memory. An earlier occurrence of the same
   input sequence in this row can report what actually followed it.
   Prefer the longest match, then the most recent. The response must
   already be observed. Unknown units cannot match each other.

The same comparison and learning circuit applies to all three. For a
matching address, use its evidence. For the other two, use the longest
local address supporting either proposal. Also compare support at the
last input and presence in external memory. Share the result of a
contest across disputes with the same evidence relationships, regardless
of symbol identity. A more specific address also sees magnitudes (binary
widths of counts and lengths). Both record wins for each side. Use a
specific preference if a single contrary outcome would still leave a
strict lead; otherwise consult the broader preference under the same
rule. Ties and insufficient evidence leave the incumbent in place.
Latch every contest before teaching from the actual external outcome.
Two misses change observed associations without crediting either route.

## REFLECT

Freeze the new state before scoring. Compare all three connected with
all disconnected. Disconnect each of the three individually on the same
checkpoint, and disconnect the learned preferences while passing every
available proposal. Keep every result. Prompt memory and forecasts freeze
when generation starts. Only the hypothetical history advances. Detect
exact repeated predictive state using both the local depth and the actual
prompt length. No token cap or external stop rule.

## SYNTHESIZE

Use the same WikiText-2 validation split, raw unit denominators, eight-word
prompts, original scorer and full-response checks. Preserve train and
validation decisions, including every displacement of a correct choice.
Count working-memory transfers absent from the training transitions.
Compare the previously traced gain and loss without changing their inputs.
The designer supplies available proposals, order, evidence features,
pooling rule and circuit wiring. Inspect where earlier observations now
affect later decisions. Do not tune or select after scoring. Test stays
reserved.
