# Can a switching circuit learn which delayed response earns reward?

[Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
· [DeepMind bsuite revision 028dede](https://github.com/google-deepmind/bsuite/tree/028dede719da6a4872acf87ed13df5ade7dfd98f)

## RAW — what does the public environment present?

The [environment](https://github.com/google-deepmind/bsuite/blob/028dede719da6a4872acf87ed13df5ade7dfd98f/bsuite/environments/memory_chain.py#L60-L97)
shows a sign, then scores a binary action later. A designer who knows
the convention could preload the response to each sign. That would
test retention. Can a blank machine discover the two responses from
the rewards it earns? How much does that cost on the public score?

There is an important timing detail. Reset presents the observation
at time zero. The first step produces that observation again before it
advances the clock. For length one the scored choice can still see the
sign. At other lengths there are intervening choices where the context
is zero. A switch toggled once per sighting would lose its memory on the
second presentation. What can keep repeated evidence from cancelling
itself? Can the delay be varied without changing any connection?

The experiment uses a single bit and the query index is always zero.
A circuit can respond at every step without deciding when a reward will
come. Could the score therefore mask a failure of learning, or a failure
of memory? The loader defaults to seed zero on every length. Do the
23 settings replay the same sequence? Counting trials as independent
draws would then overstate the evidence. We need the actual observations,
actions and rewards, including the initial errors. A score that counts
how many lengths clear a threshold also needs the underlying error counts.

## NODES — what must be distinguished?

1. The sign of the observed feature and the action it rewards.
2. Seeing a feature twice and seeing a second independent feature.
3. Working state within an episode and reply state across episodes.
4. The action already taken and the subsequent feedback allowed to change it.
5. Upstream evaluation and stricter checks on individual episodes.
6. Repeated trials and distinct cue histories.
7. A public task and a controller designed specifically for its interface.

## REFLECT — tie each effect to a control

**The earlier cue must still select the correct reply switch when the
reward arrives.** The time of reward alone cannot address that switch.
Use two symmetric input channels for the two signs. An occupied channel
returns its incoming pulse to set itself again. Keep a distinct reply
bit per channel and toggle the addressed bit on a loss. In a stationary
binary task a wrong action determines its replacement. Supply this rule,
the cue field, the two input codes, clock and episode boundary. Give the
learner no sign-to-action mapping, time, index, length, seed, correct
label or previous action from the host.

Compare a blank circuit with and without its two correction wires.
Compare the supplied response mapping with and without retention, so
erasing a cue cannot be mistaken for a failure to train. Require every
action and update to arise from local switching and timed copies.

## SYNTHESIZE — freeze before the first sweep

* Use only `memory_len`, all `sweep.MEMORY_LEN` IDs in order, unchanged
  defaults, 10,000 episodes each. Run the upstream experiment loop,
  CSV logger, reload and `analysis.score`. Start fresh per ID and arm.
  No warm-up, early stopping, retries on errors or tuning on the results.
* Primary: `learn` from all switches blank. Controls: `cut` starts
  blank with the two correction copies removed; `given` also removes
  them but primes the positive reply with one pulse; `erase` takes
  that primed circuit and clears the cue after every choice. Use fresh
  official environments for all four arms.
* Budget: two 2×1 boards and one 2×2 board, ten timed copies, 15 ticks
  per action and per terminal feedback. Measure initialization separately.
  The clock must execute all ticks without an action lookup. Record each
  observation, action, terminal reward and resulting switch field.
* Report the official fraction of lengths with normalized regret strictly
  below 0.75, plus counts correct, losses, return and steps. For learning
  require at most one error per length and no repeats after either sign's
  first exposure. For supplied retention require every episode correct.
  Report any discrepancy even when the official score is maximal.
* Check all possible switch fields and inputs against the archived site
  interpreter. Check the learning mechanism separately on all four
  binary mappings. Reconstruct the observations and every action, state,
  reward and score from the measured cue sequence. Check whether the cue
  histories coincide. Keep diagnostics outside the public score.
* Standalone host experiment only. Preserve production, weights, previous
  circuits and device. Stop at this benchmark.
