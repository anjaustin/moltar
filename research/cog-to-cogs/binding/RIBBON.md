# Where did “is” and “measures” diverge?

**RAW.** In the original and revised [delivery trials](../transfer/README.md)
only case 90 produced different natural drafts on host and phone.
After `The red ribbon` the next token was ` is` on the M4, ` measures`
on the Motorola. Both finished correctly. Use the revised trial's
112-token prompt and its complete two token sequences without changing
either. Freeze the recording and comparison programs, build identities
and input checksums before collecting any new scores.

**NODES.** Record the first four vocabulary distributions with no
callback, then observe every residual sum during the prompt and the
three shared decoder inputs. Include the input embeddings, operations
in the first convolution, final normalized vectors and all four
vocabulary arrays. Require the two runs on a platform to match
through EOG and every one of those vocabulary scores to agree. Use
two threads, CPU only, the same model and libraries on each device as
the delivery trial, and a sanitizer recording on the host. This test
replays fixed IDs. It does not perform retrieval or change the chat.

**REFLECT.** In both directions exchange just one whole boundary
(embedding, each of 32 residual sums, output normalization) throughout
the four calls. Recompute all later operations for the whole prompt
and each decoder input. Also overwrite all boundaries in one run.
Before each overwrite compare the receiver's output to the donor's
recording. With the prior boundaries restored this measures differences
generated within each residual branch, including its state updates.
The control restores the receiver's own recording and must give the
exact original scores. Do not force any sample. Stop edits at an
earlier divergence and always allow the answer to finish naturally.

**SYNTHESIZE.** Check every score and identify the first differing
recorded operation and position. Compare candidates, winners, complete
output and exact vocabulary equality separately. Report all reversals
as the boundary advances. If the final normalized vector suffices,
distinguish upstream arithmetic from the output projection. A boundary
that transfers the winner on this question need not transfer all scores,
explain other hardware discrepancies or improve factual accuracy.
