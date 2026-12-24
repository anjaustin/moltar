# Which connection broke generation?

## RAW

Use the two trained [document readers](../README.md), their paired controls,
the original WikiText-2 validation rows and all 1,893 prompts. The original
readers entered 424 and 386 cycles. Both controls entered zero. The learned
path state and class scores have matching digests within each pair. The
document readout also shortened responses that reached END.

## NODES

The observer stores external inputs, their forecasts and recent distinct
inputs. The generator gets a private copy of the history and one forecast
at the boundary. Only the external clock can move the observer. Test these
connections in the simulator with every learned register frozen:

| Mode | First decision | Later document challenges to the generator |
|---|---|---|
| `local` | path | none |
| `split` | observer | none |
| `late` | path | original moving list |
| `mixed` | observer | original moving list |
| `snapshot` | observer | only observed cues, frozen through the last prompt input |
| `echo` | observer | only generated cues |

`split` is the requested separation. The other modes isolate the effects
of the handoff, repeated challenges and generated cues. In every mode
the path can read the private generated history. A cue precedes the
current input; it becomes eligible on the following decision, just as in
training. No new thresholds, text-specific rules, sampling or length limit.

## REFLECT

1. Require the original forced answers, the `mixed` and `local` free
   recordings including cycle entries, and both original topic scores to
   reproduce. Require the handoff to equal the observed forecast and
   generation to preserve the observed history, working memory and forecast.
2. Record the first change from the path on each mixed trajectory. At
   that exact step suppress the override once and restore the original
   wiring. Separate direct END choices from changed routes to END.
3. On every mixed cycle inspect one complete repeated period. Check
   which decisions require an override, the cue's origin, pair support,
   competing proposals and class scores. At each changed phase take
   the local choice once, then reconnect. Separately disconnect all
   later challenges starting at cycle entry. Run each branch to END,
   missing or another exact repeated state. Count returns to the same
   emitted cycle separately from different loops.
4. If `snapshot` still loops, generated cue insertion is unnecessary for
   those failures. If `echo` loops, observed cues after handoff are
   unnecessary for those failures. If a period has no effective override,
   distinguish steering into that period from sustaining it.

## SYNTHESIZE

Report results for both checkpoints, including any newly introduced
failures, prompt-word reuse with the original guards, and paired losses
on naturally ending and looping responses. Keep missing predictions,
unknown units and END distinct. The original scoring protocol, trained
checkpoints, original failures, production paths and official test split
stay untouched. This is an inference intervention on previously examined
validation data. Neither termination nor word overlap establishes meaning.
