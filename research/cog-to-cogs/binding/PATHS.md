# Follow-up: does the effect survive an intact answer?

**RAW.** At one natural answer step, changing the keys at the two clock
positions on one head of block 14 shifted the candidate margin toward the
new assignment in 64/64 directions. Few full answers changed. The
[first test](PROTOCOL.md) did not modify the prefill or prior reads.

**NODES.** Reuse all 64 exact prompts. Exchange only the printed labels
while holding the requested bus, order of routes, and clock tokens fixed.
During the initial prompt evaluation, transplant the donor's **post-RoPE
cached keys** for the two differing numerals, all eight KV groups, before
that layer reads them. Apply all 64 subsets of the six attention layers.
Let the downstream computations and every generated token run normally.
Do not patch subsequent generation steps. All positions are zero-based.

**REFLECT.** Record bitwise differences at the two numeral rows in each
layer's natural keys and values. For all layers together add controls:
values at those two rows, keys and values there, keys only at label
positions, keys everywhere except the selected two numerals, and keys
and values at both complete clocks (including the colon). Also transplant
keys and values from the first label to the end of the prompt as a broad
control. Require exact through-EOG matches with the previous natural
replays for unaltered generation and empty interventions. Include wrong
answers. Never condition the run on a successful choice.

**SYNTHESIZE.** Report exact donor sequence transfer in both directions
for pairs with two distinct correct answers, broken down by field. Count
disruption on pairs that originally had identical replies. For each field
compute the smallest fixed subset that transfers every eligible answer
in both directions, or report the maximum if none does. A passing subset
is sufficient for these observations. It need not be the unique causal
path, a general algorithm or a remedy for natural errors.
