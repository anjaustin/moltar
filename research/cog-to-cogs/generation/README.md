# What can the cellular fabric generate?

**The wired fabric can implement a finite digital generator. The bare
rectangle runs out of activity. And a particular generator can run out
of information long before it runs out of computation.** These are three
different limits.

We built a small word model from the existing switch rule and timed
copies. It learned which bit of an earlier word to remember. Then we
moved the relevant word beyond its reach. Separately, we used the same
gates to choose a token from all 65,536 scores at 225 recorded positions
in Moltar. Both experiments ran on the host.

[Design before measurement](PLAN.md) · [Evidence and reproduction](EVIDENCE.md) ·
[Word model](language.py) · [Token selection](scores.py)

## One real decision, end to end

Take this [recorded case](../bedrock/observed/binding.jsonl#L89):

> Bus M goes to Knoll, and bus K goes to Moss.
> On today's schedule M leaves at 09:25 and K at 09:15.
>
> What is the destination of the bus leaving first?

The facts imply **Moss**. The frozen generator answered **Knoll**.
Following the error makes the difference between executing a model
and establishing a fact concrete.

1. **Assemble the evidence.** Ordinarily Moltar [packs](../../memory/chat.c#L205)
   retrieved passages and selected history around the user's question.
   The recorded test supplied the two ranked passages directly, with
   an empty session. The rendered prompt, including role markers and
   instructions, occupied 116 token positions.
2. **Represent the prompt.** The tokenizer supplies integer IDs. The model
   looks up a learned 1,024-component vector for each ID. A token can be
   part of a word. Its initial vector is reused across contexts.
3. **Compute context.** The [LFM2 graph](https://github.com/ggml-org/llama.cpp/blob/2cce9fddb7064da34bf69a8539cebd8032713011/src/models/lfm2.cpp)
   processes the prompt, retaining both short convolution histories and
   attention keys and values. At generation time each new token adds to
   this working state. The weights stay fixed.
4. **Score alternatives.** After generating `The destination of the bus
   leaving first is`, the model projected the current normalized vector
   onto the vocabulary. From archived row 138, the first two logits were
   `11.09848690032959` for ` Kn` (8459) and `10.97578239440918` for
   ` Moss` (41749). A logit is a score before probability normalization.
5. **Choose and feed back.** Greedy selection chose 8459. Its ID became
   an input to the next computation. The next piece was `oll` (1255),
   followed by `.` (523), then end-of-generation (7). The end ID stopped
   decoding and contributed no printed text. The [recorded snapshot](test_generation.py)
   contained the completed answer.
6. **Check the claim separately.** K leaves ten minutes before M and K
   goes to Moss. The cellular comparator reproduced the model's choice
   exactly. It received no timetable from which to infer the destination.

### Where the probabilities came from

A generative model describes a distribution over possible outputs. A
causal language model factors the probability of a completed reply into
successive conditional probabilities, including the probability of ending:

```text
P(reply, END | prompt) = product over t of P(token[t] | prompt, token[0:t])
```

**Training.** A common neural training procedure selects and prepares
examples, assigns token IDs, and supplies the true preceding tokens while
predicting each next token. A causal mask prevents access to future
positions. For scores `z`, softmax gives `p[i] = exp(z[i]) / sum(exp(z))`.
The loss for observed token `y` is `−log p[y]`. Its derivative with
respect to score `i` is `p[i] − 1[i=y]`. Backpropagation applies the
chain rule through the operations that produced the scores. An optimizer
uses the resulting parameter gradients and possibly its own stored state
to update shared weights. Repeated examples can therefore change
predictions for contexts that never appeared verbatim.

Evaluation on held-out data, instruction tuning or preference training,
checkpoint selection, conversion and quantization can follow. The
[deployed weights](../../../README.md#checkpoints) and inference graph do
not identify the exact training examples, optimizer history or sequence
of post-training decisions that produced this checkpoint.

**Inference.** The chosen token supplies the next input. The default
greedy rule can take the maximum directly. With sampling enabled, the
[configured filters and sampler](../../memory/chat.c#L60) change the
selection distribution. The [generation loop](../../memory/chat.c#L347)
checks the end token before consuming another position. Context exhaustion
is a failure. There is no separate response-token limit. Moltar validates
the text, optionally verifies it, and may save the exchange. On the next
turn it clears the model's working memory before processing the new prompt.
Persistent conversation records, working state and learned weights have
different lifetimes.

**Three distinct returns.** The generated token affects the next token.
A training error affects future parameters. A verified external outcome
can change what evidence the system should seek. Generating a plausible
continuation supplies the first of those signals. It does not establish
that the continuation is true or automatically train the model on it.

### Why the same error can require opposite updates

Consider a single weight `w` receiving an activation `h`. It predicts
`p = sigmoid(w × h)`. For binary cross-entropy with target `y`, the
derivative with respect to the score is `p − y`. The derivative with
respect to the weight is `(p − y) × h`. Set `w = 0` and `y = 1`:

| Local activation `h` | Prediction | Loss | Score error | Weight derivative | Gradient descent |
|---:|---:|---:|---:|---:|---|
| +1 | 1/2 | ln 2 | −1/2 | −1/2 | Increase `w` |
| −1 | 1/2 | ln 2 | −1/2 | +1/2 | Decrease `w` |

An updater seeing only the weight, prediction, label, loss and score
error must act identically in these two cases. It cannot reproduce both
gradient steps. One recoverable sign distinguishes them here. In a
network, the backward computation needs the relevant activations and
local derivatives, or enough information to recompute them. This is a
requirement on the **return path and its memory**.

If switches execute a numerical learning algorithm, they can carry the
encoded values for its forward and backward calculations. If we instead
want to learn the switch connections themselves, a hard binary routing
choice has no ordinary smooth derivative that tells us which wire to
change. A discrete search, a differentiable approximation, or an
experiment comparing the outcomes of alternative routes would need
its own learning rule. The word model below uses discrete search.

### Inside one LFM2 layer

For each position, normalize the running vector `h`, mix information
across positions, and add the result to `h`. Normalize again, transform
within that position, and add again.

| Function | Features used | What must the fabric carry? |
|---|---|---|
| Short convolution, ten layers | Input projections `B, C, X` | Filter `B × X` over the current position and two predecessors, multiply by `C`, then project. Retain the last two gated inputs per channel. |
| Attention, layers 2, 5, 8, 10, 12, 14 | Queries, keys, values, position | Normalize queries and keys, apply rotary position encoding, compare each query with available keys, normalize scaled dot products, sum weighted values and project. There are 16 query heads and 8 key/value heads in each such layer. |
| Feed-forward, every layer | The vector at this position | Two projections to width 4,608, a SiLU gate multiplied by the other projection, and a projection back to 1,024. |
| Residual additions and RMS normalization | Previous vector, updates and their scale | Preserve the old vector until its update arrives; compute a reduction over components and rescale. |
| Final readout | Last normalized vector and learned token rows | Score all 65,536 possible IDs. This checkpoint shares the embedding and output matrix. Its [measured arithmetic](../bedrock/README.md#which-arithmetic-produces-the-winner) includes quantization and rounding. |

Attention here computes a **weighted mixture of available values**.
The earlier [feedback experiment](../semantic/feedback/README.md)
selected **which observation to acquire**. They can cooperate. One can
also run without the other. Neither operation guarantees correct binding
of an entity to its attributes.

## An end-to-end generator on switches

The small model learns counts of words following a context, including
end-of-sequence. Dividing by the total for the context gives its fitted
next-word distribution. This is a maximum-likelihood estimate for a
fixed context partition. It needs no gradient update.

```text
training strings → fixed word IDs → observed transitions → candidate counts
                                                        ↓
                              choose a context feature and freeze its counts
                                                        ↓
start or given prefix → context → next-word weights → choose ID → end?
                           ↑                              │        └─ yes → text
                           └─────── updated context ──────┘ no
```

The host splits words, maps IDs, clocks the circuits, stores intermediate
bits, supplies the draw inputs and renders text. The circuit computes
count changes, feature scores, feature selection, next-word selection,
the next context and the stop bit. See the [division of work](EVIDENCE.md).

For one language, `red lights` precedes `flash` and `blue lights`
precedes `glow`. Either sentence can end there or add `sometimes`.
A second language exchanges the verbs. We tried both languages under all
720 numberings of the six ordinary words. Each fit used the same training
sentences for that language, with the chosen numbering.

| What survives in the context? | Exact complete distributions / 1,440 | Both color prompts right under greedy decoding / 1,440 |
|---|---:|---:|
| Last word | 0 | 0 |
| Last word and the lowest bit of the preceding ID | 864 | 864 |
| Last word and a bit chosen during training | **1,440** | **1,440** |

The selected feature came from four choices: none or one of three bits.
The learner preferred the choice causing the fewest pairs of identical
contexts with different successors. It received no color or verb labels.
The result measures fit across encodings of two small languages. The
examples used to fit a distribution cannot also establish generalization
to unfamiliar prose.

### A case the model cannot represent

Refit on `red lights sometimes flash` and `blue lights sometimes glow`,
then on the two sentences with the verbs exchanged. Before the verb,
both prefixes end in `lights sometimes`. Every permitted context is
identical for the two colors. The fitted parameters also agree between
the two languages for each fixed vocabulary. **All three procedures
matched 0 of 1,440 distributions.** Each assigned half its probability
to sentences absent from its training language.

There is a short proof. Let `S(h)` be all the state available for
predicting from history `h`. With fixed weights, equal states and the
same distribution of future draws give the same next-token distribution.
If the target requires different distributions, no downstream function
of that state can meet both requirements. For two equally weighted
prefixes requiring opposite verbs, assigning probability `p` to one
verb and `1−p` to the other gives average success `1/2`.

The target itself needs only one bit to distinguish the two colors.
The failed model obliges that bit to come from the immediately preceding
word. A latch that kept the color distinction alive until the verb would
have enough information for this choice. Learning **when to write,
preserve, read and clear** such a latch is a different experiment.

## Which parts cannot be modeled?

| Boundary | Consequence |
|---|---|
| **One bare finite rectangle** | Pulses travel north or east. After the last injection, a `w × h` rectangle drains within `w + h − 1` updates. Switch orientations survive, but the rectangle cannot launch the next token on its own. Recurrence needs a return path, a new drive or an explicitly unrolled calculation. |
| **Switches with clocks, timed copies and sufficient storage** | Timed switch pairs implement AND and NOT, so any specified bounded digital operation can be expressed as a finite Boolean circuit. This includes arithmetic for a forward pass, a gradient algorithm and an optimizer. The proof supplies no practical size or speed bound. |
| **A particular representation** | Once histories requiring different futures are indistinguishable at every accessible input, further computation cannot recover the difference. Extra evidence or a better route for retained state is necessary. |
| **Closed deterministic execution** | Identical complete starting states and inputs give identical outputs. Fresh independent randomness needs an entropy source. A seeded pseudorandom generator is itself a finite deterministic computation. |
| **Finite resources** | Fixed storage cannot preserve arbitrarily many independently relevant facts. Exact arbitrary real arithmetic also exceeds a fixed digital representation. Deployed software instead specifies finite arithmetic; rounding, operation order and seeds matter for exact replay. |
| **Missing information about the world** | A text continuation cannot decide which of two indistinguishable source histories actually occurred. A verifier sharing the same missing premise faces the same limit. See the [delivery counterexample](../semantic/redteam/README.md). |

For the actual score rows the circuit reproduced **225/225 selections**
from **14,745,600** stored scores. Of those positions, 160 occurred in
natural replies and 65 used diagnostic prefixes. This verifies greedy
selection given the scores. The much larger task of producing those
scores with the cellular fabric remains open, as do neural training at
scale, reliable feature discovery and any hardware advantage.

### Beyond language

An image diffusion model can train on examples corrupted with known noise.
During generation it can start from noise and repeatedly apply a learned
denoising update conditioned on a prompt and timestep. A latent variable
model can sample a compact code and decode it into observations.
Their generation loops have different state, training targets and
stopping rules. The finite-circuit argument applies to their specified
digital operations as well. The measurements here concern text only.

The most useful next distinction for Moltar is between **implementing
an already specified computation** and **discovering which distinctions
to keep**. A decisive test would vary the distance and distractors
between a cue and its use, hold memory fixed, withhold the rule for
retention, then test new distances and changed objectives. Score the
full output distribution, individual failures and the cost of storage
and communication separately.
