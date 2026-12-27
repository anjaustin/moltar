# P0: LFM2.5-350M on the M4

The frozen BF16 model answered **19 of 48** development questions
correctly with Liquid AI's recommended settings. Every response was a
single integer token followed by EOS. The failures were wrong values.
The second load reproduced every token across all three decoders. The
two-token limit is a prefix check of greedy output, so it supplies no
extra independent observations.

| Decoding | Correct | Both correct | Changed target | Unchanged target |
|---|---:|---:|---:|---:|
| Greedy | 20/48 | 9/24 | 5/16 | 4/8 |
| Recommended, 0.1 | 19/48 | 8/24 | 5/16 | 3/8 |
| Warmer, 0.7 | 17/48 | 6/24 | 4/16 | 2/8 |
| Greedy capped at two | 20/48 | 9/24 | 5/16 | 4/8 |

All correct answers came from the 24 room corrections. Accuracy
conditional on completion equals overall accuracy in each row. No
invalid formats, truncations or repeated spans occurred. Each decoder
gave the same answer on both sides of one changed-target pair.

## Which number did it choose?

In the first prompt the red shelf starts with 13 books. Seven are
removed and 27 added. The blue shelf has five. The answer is 33; both
greedy and recommended decoding gave 27. When three books were added
instead, the answer became nine. Both gave three. Across the 24 book
questions, the draft matched the quantity added **22 times** under
greedy decoding, **21** with recommended sampling and **16** with
warmer sampling. The last addition is always smaller than the correct
total by construction. Changing the draft with the evidence alone is
insufficient for this task.

The arithmetic results have a floor effect. They provide a particularly
weak basis for estimating regression or general reasoning ability.
Keep this finding visible in the [pilot](PROTOCOL.md); selecting easier
variants after seeing these results would change the experiment.

## Adapter compatibility

The [runtime inventory](records/model_manifest.json) found 354,483,968
BF16 parameters, 24 attention linears, 48 feed-forward linears, 20
linears in convolution modules, ten convolution kernels and the output
head. The adapter used only the value and output projections in
attention blocks 12 and 14 (zero-based). PEFT 0.22.0 splits the square
roots of the singular values between its two frozen factors. Its
`weight_tying=0.75` maps four targets to one shared vector. The four
rank-four cores together had 16 independent coefficient directions.

The [smoke test](pilot.py) used a disposable supervised first-token
step on training rows 0, 1, 36 and 37. It left the base weights
byte-identical. Zero initialization reproduced the base logits, and
fresh adapter reload reproduced the updated logits exactly. The
pre-clipping gradient norm was 1.1911. The safe BF16 merge changed
730,050 weight entries. After serialization and reloading, all four
greedy replies matched the unmerged replies. Across the four final
prompt positions the logit RMS difference was 0.03987 and the largest
absolute difference was 0.265625. Two of the four replies were wrong.

The 16 FP32 coefficients occupy **64 bytes**. The adapter's saved
weights (including bases and projections) took 120,488 bytes; the
directory with configuration and generated model card took 126,378
bytes. The merged model directory took 708,985,883 bytes. See the
[merge record](records/merged_model_manifest.json). This establishes
compatibility for the smoke probes only. It says nothing about a
merged policy's quality after reinforcement learning or performance
after quantization on a handset.
