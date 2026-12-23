# Do the platform rotation tables explain the other divergent answers?

**RAW.** The [single ribbon case](ROUNDING.md) established a path from
the platforms' different sine results to different correct wordings.
In the [repetition experiment](REPETITION.md) cases 27, 118 and 135
disagreed on the first token. Keep those three cases, the first-token
disagreement from study 24, verification 50, coverage 55, 69 and 71,
the earlier long science answer and the ribbon control. All are exposed.
Use the ten original prompts, both complete sample sequences and their
first differing indices. Freeze exact inputs, selected traces, programs,
binary and library identities and scorer before any model execution.

**NODES.** Use the current two-thread CPU builds, fixed checkpoint and
3,072-position context. Recompute each platform's angle, cosine and
sine table using the pinned model parameters. At all six attention
blocks, record the inputs to the positional rotation before the
in-place operation. Recompute the native result with the observed
rounding order, counting all coordinate mismatches. Check the same
arithmetic during natural and crossed runs. For the intervention,
change only the table of sines and cosines to that measured on the
other CPU. Recompute both queries and keys throughout the prompt and
generation from the receiver's own changing inputs. Exchange no model
state, no vocabulary scores, no labels and no sampled tokens.

**REFLECT.** Compare each machine's own natural answer with the original
complete token sequence. Check the local tables against the previous
112-position measurements and the previously recorded ribbon scores.
Run host sanitizer controls for both conditions. Require the same
angles and exact reconstruction of every native rotation before
attributing results. Check the **whole vocabulary** at the originally
divergent sample when prefixes agree. Separately compare each full
greedy reply through EOG with the other machine's complete natural
answer. Include the long answer even if its first disagreement is
resolved but its continuation still differs. Missing matches count
as failures. Use the authorized guarded staging and cleanup procedure
and preserve the prior records and any launch failures.

**SYNTHESIZE.** Report exact score matches and whole-answer matches
separately in each direction. Changing a table tests its sufficiency
as a group. A match does not identify one decisive entry, establish
the only possible cause or establish factual correctness. These are
fixed-prompt replays with current binaries; the earlier experiments
used several builds. Nothing in ordinary inference is modified.
