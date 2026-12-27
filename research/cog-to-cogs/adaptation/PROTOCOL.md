# Does a small random adapter help a complete reply?

Freeze this exploratory P0/P1 pilot before scoring the baseline or
optimizing any weights. Run on the M4 with PyTorch MPS, eager attention
and the Hugging Face chat template, one user message, no system prompt
or demonstrations. Keep the base in BF16. Use FP32 adapter arithmetic
and optimizer state. The checkpoint is
[LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3)
at `9921cd4d82c0e3986887aa4b376f9446729ef8a3`. Use Python 3.12,
torch 2.16.0, Transformers 5.27.1 and PEFT 0.22.0. No production
model, external verifier, retrieval, or historical Moltar examples.

## Inputs and grading

[Generate](tasks.py) original inventory changes and register updates.
Train on 36 pairs (72 prompts); report on 24 development pairs (48
prompts) with different wording, domains and fact order. In each
family, eight development pairs change a decisive number and four
change only an irrelevant number. Require both complete answers for
pair credit. Count identical drafts on changed targets. Separately
report both-correct on unchanged targets.

The [manifest](task_manifest.json) also reserves 24 new in-domain
pairs and 24 pairs on scheduling and two-step lookup. No pilot
training, inference or tuning on either reserve. The generator is
public; these are prospective internal controls, not a blind study.
Hash the sorted addends and subtrahend, or the queried old and new
values, into disjoint partitions. Check generated prompts and keys
for collisions across splits. Only the paired distractor controls may
reuse a key within a split. Each split has separate source templates.

Use the whole decoded response up to the first EOS (token 7). Keep
other special tokens. Strip surrounding whitespace. Accept exactly
the expected unsigned base-ten integer with no leading zeros. Record
wrong integers, invalid format and truncation separately. A correct
prefix at the limit earns zero. Count three consecutive copies of a
one-, two- or three-token span as repetition. Report pass@1, completion,
accuracy conditional on completion, and both-correct pairs. Preserve
raw IDs and text so a recount can check the classifications.

## P0

Evaluate A0 greedy (no penalty), A1 recommended sampling (temperature
0.1, top-k 50, repetition penalty 1.05), and a warmer control (0.7,
same top-k and penalty). Use a budget of eight new tokens including EOS.
Also score a two-token cap from the greedy prefix. Fix evaluation
sampling seed 1729 independently of training. Use identical batches of
eight in ledger order. Repeat the full baseline from a fresh load and
require identical tokens and grades.

Inspect every linear and convolution at load. Select only value and
output linears in the last two attention blocks, in model order.
No convolution, embeddings or readout edits. Check zero-initialized
TinyLoRA, gradients, one FP32 optimizer step on training examples,
save, fresh reload and safe BF16 merge. Use rank 4, one shared vector
of 16, projection seed 41. Require exact zero-step and reload logits,
finite nonzero gradients and changes, frozen base weights, and identical
greedy tokens on four training probes after merge. Compare all final
prompt logits: RMS difference ≤0.15 and maximum absolute difference
≤1.25. Serialize and reload the merged model. Report full storage,
changed BF16 entries and drift. Stop before P1 if these checks fail.

## P1

Use the same four linears for A2 (ordinary LoRA, rank and alpha 2,
learning rate 0.001) and A3 (random TinyLoRA). Primary A3 is rank 4,
u=16, full sharing. Repeat **both** primary arms at training seeds
41, 43, 47, 53 and 59. At seed 41 also vary one factor at a time:
rank 2 or 8, u=8, 32 or 64, or two groups with u=8 to keep 16
coefficients. Use TinyLoRA learning rate `0.004 * sqrt(8/u)`.
Report actual group membership, rank of stacked projection maps,
trainable scalars and bytes, saved adapter bytes including factors,
update norm, gradient norm, time, and reward. Record all arms.

One shuffled pass of 18 batches of four prompts per arm. Draw four
independent on-policy continuations per prompt (temperature 1, full
vocabulary, four new tokens including EOS). Binary reward uses the
same whole-answer checker. Use REINFORCE with the mean reward of
the other three draws as baseline, summing token log probabilities
through EOS. Average over all 16 draws. Adam with default betas, zero
weight decay and gradient norm clipped to one. Match prompts, sample
budget and steps across arms; time each arm separately. No early
selection or best-of-n scoring. Evaluate the final unmerged adapter
under greedy and recommended decoding. The P0 smoke edit is discarded.

Primary comparison: A3 versus frozen under recommended decoding on
the 48 development prompts. Report all seeds and median paired change;
bootstrap 10,000 times (seed 913), resampling training seeds and whole
development pairs within family and change condition. Use the 2.5th
and 97.5th percentiles. Also report A2 and greedy comparisons. A lead
worth investigating requires a positive lower bound, positive median
under greedy, and no median loss of correct pairs in either family.
Otherwise record a negative or inconclusive pilot and stop. These small
development results cannot establish held-out transfer, structural
guidance, or compatibility with Moltar's production quantization.
