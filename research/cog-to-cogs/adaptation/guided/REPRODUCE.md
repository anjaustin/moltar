# Reproduce the guided projection comparison

## Check the records

Run from the repository root with Python 3.9+ and assertions enabled.
These checks need neither PyTorch nor a model. They verify the hashes,
regenerate pairs, repeat template and block selection, regrade token
sequences, check the reward and norm logs, and resample the paired
comparisons. The model-free suite includes the unit tests.

```bash
S=research/cog-to-cogs/adaptation/guided
python3 -IBS -m unittest discover -s "$S"
python3 -IBS "$S/recount.py"
python3 -IBS "$S/recount.py" --detail
python3 -IBS "$S/plot.py" | diff - "$S/transfer.svg"
```

The [freeze](freeze.jsonl) covers the generator, protocol, inherited
runtime code, pinned packages and all allowable template variants. Each
`records/*.jsonl` file contains one complete record. For a fitted group,
`names[k]` identifies `steps[k]` in `fit-*` and `ids[k]` in `eval-*`.
The numerical suffix is the training seed and group, respectively.
Within an evaluation stream, the first 48 replies are development, the
next 64 transfer and the last 32 retention. A reply stores token IDs
through EOS or the cap. Each file's `pieces` map reconstructs complete
text. The live collector checks that individual token pieces concatenate
to the full tokenizer decode. `recount.load()` returns all prompts and
decoded responses. Treat the two samples as two pass@1 measurements.
For an expanded CSV with every prompt, reply and failure category, use
`python3 -IBS "$S/recount.py" --csv > eval_results.csv`. Indices and
pair IDs are local to the named panel. The compact token records are
the source for both this export and the statistical analysis.

With the pinned PyTorch environment, reconstruct the directions **without
the checkpoint**:

```bash
"$P" -IB "$S/diagnostics.py"
```

`probes.jsonl` contains single-precision measurements rounded to nine
significant decimal digits, verified to round-trip exactly. `a` and `g`
are the 96 profile activations and log-likelihood gradients. `diagnostic`
holds the gradients on 64 optimization inputs. Columns concatenate 12
row-major 4×4 cores in `profile.jsonl` module order. The script checks
the projection hashes, eigenvalues, captured energy and overlap. The
leave-one-pair-out stability and whole-block rankings are additional
diagnostics. The angle statistic `overlap` is the squared Frobenius norm
of the cross-product of the two orthonormal maps divided by 16.

## Repeat the live experiment

Use an M4 with MPS, Python 3.12 and the same [pinned dependencies](../requirements.txt)
and [model files](../checkpoint.sha256) as P1. Review the
[LFM license](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE)
before downloading. Only the initial setup uses the network. Use a new
lab directory outside the checkout. No original model files, P1 evaluation
records, saved conversations or production binaries are needed.

```bash
set -eu
S="$PWD/research/cog-to-cogs/adaptation/guided"
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-guided.XXXXXXXX")
export TMPDIR="$D" HF_HOME="$D/hf"
mkdir "$D/lfm" "$D/records"
python3.12 -m venv "$D/env"
P="$D/env/bin/python"
"$P" -m pip install --no-cache-dir --only-binary=:all: -r "$S/../requirements.txt"
URL=https://huggingface.co/LiquidAI/LFM2.5-350M/resolve/9921cd4d82c0e3986887aa4b376f9446729ef8a3
while read -r hash name; do
  curl --proto '=https' --proto-redir '=https' -fsSL --retry 3 "$URL/$name" -o "$D/lfm/$name"
done < "$S/../checkpoint.sha256"
(cd "$D/lfm" && shasum -a 256 -c "$S/../checkpoint.sha256")
"$P" -IB "$S/runtime.py" "$D"
"$P" -IB "$S/probe.py" "$D"
"$P" -IB "$S/audit.py" "$D"
"$P" -IB "$S/trial.py" "$D" baseline
"$P" -IB "$S/trial.py" "$D" both --groups 0 &
left=$!
"$P" -IB "$S/trial.py" "$D" both --groups 1 &
right=$!
wait "$left"
wait "$right"
"$P" -IB "$S/intervene.py" "$D"
"$P" -IB "$S/compatibility.py" "$D"
"$P" -IB "$S/diagnostics.py" "$D/records"
python3 -IBS "$S/recount.py" "$D/records" --seal
```

`trial.py` batches four independent policies in a single model call.
Group 0 contains A3, A6 and both A7 controls. Group 1 contains A4 and the
three A5 variants. The two groups can run sequentially on a smaller
machine using `both` without `--groups`. `fit` and `eval` can also run
separately, including `--seeds 101` for a single seed. Repeat the same
command to reuse finished groups in the same lab. Never have two writers
for the same group. Checkpoints and coefficient vectors are disposable.
Keep the lab until all processes have exited and `--seal` has succeeded.
The live timings include device contention when jobs overlap.

The model starts in BF16. The [batched adapter](runtime.py) uses the
TinyLoRA parameterization directly to share forward passes. Each 64×16
map is embedded in 192 rows with zeroes outside its two active blocks.
The explicit update on a selected linear is `U @ C @ Vt`: the singular
values are absorbed by changing the fixed projection coordinates. The
CPU SVD, matrix multiplies in the adapter and gradients use FP32; the
small eigendecompositions use FP64. The result of adding an edit to each
linear output is rounded back to BF16. No convolution, embedding or base
weight is optimized. This experiment evaluates unmerged policies only.

The audit repeats profiling and checks the exact direction hashes after a
fresh load. It changes the other three arms' coefficients at fixed batch
shape, checks the selected arm's logits and derivatives, and checks for
zero derivatives in the other arms. The baseline also checks all four
batch positions with the hooks bypassed and with zero maps. Keep this
shape fixed: changing batch size can change MPS rounding. Different
BLAS, SVD or MPS implementations can change the result, including signs
of basis vectors. Preserve new observations separately from this run.

The [intervention](INTERVENTION.md) uses the frozen model and the profile
gradients. `compatibility.py` instead takes the final A3 and A6 vectors
for seed 101, copies the exact FP32 frames and maps into PEFT's `B`, `A`
and `P` buffers, and saves and reloads each adapter in a temporary
directory. PEFT normally distributes square roots of the singular values
between both factors and rounds them through the base dtype. Overwriting
both factors here implements the protocol's normalized coordinates.
Compare its last-prompt and forced-integer logits, argmax and joint
gradient with the batched implementation on eight calibration prompts.
The compatibility check requires matching argmax, maximum logit deviation
≤0.25 and gradient cosine >0.99. It does not merge weights or change the
main scores.
