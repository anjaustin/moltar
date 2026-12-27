# Reproducing the BF16 pilot

## Offline check

From the repository root with Python 3.9 or later, assertions enabled:

```sh
S=research/cog-to-cogs/adaptation
python3 -IBS -m unittest discover -s "$S"
python3 -IBS "$S/recount.py"
```

The [recount](recount.py) checks the locked tasks, source hashes, raw
token pieces and complete text, training order, binary rewards, number
of prompts with varying rewards, timing boundaries, trainable counts,
controls and pairs. It resamples training seeds with replacement, then
resamples whole pairs with replacement within the four family × change
strata. All five sampled seeds share each resampled panel. It uses
nearest-rank percentiles of 10,000 medians. The frozen output at
evaluation seed 1729 is fixed. The interval omits uncertainty from other
evaluation seeds or templates.

The offline check trusts the recorded token pieces and runtime
measurements. To verify them against the actual model use the live
procedure below. No model weights, adapter weights or saved user
sessions are in the published records.

## Fresh experiment

Use a Mac with MPS, Python 3.12 and a fresh directory outside the
checkout. The recorded environment was an M4 with 16 GiB RAM. Allow
space for the environment, the 709 MB base, a separate merged checkpoint
and the adapters. Review the
[LFM Open License](https://huggingface.co/LiquidAI/LFM2.5-350M/blob/9921cd4d82c0e3986887aa4b376f9446729ef8a3/LICENSE)
before use.

```sh
set -eu
S=$PWD/research/cog-to-cogs/adaptation
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-adapt.XXXXXXXX")
python3.12 -m venv "$D/venv"
P="$D/venv/bin/python"
"$P" -m pip install --only-binary=:all: -r "$S/requirements.txt"
mkdir "$D/lfm"
URL=https://huggingface.co/LiquidAI/LFM2.5-350M/resolve/9921cd4d82c0e3986887aa4b376f9446729ef8a3
while read -r hash name; do
    curl -fsSL --retry 3 --proto '=https' "$URL/$name" -o "$D/lfm/$name"
done < "$S/checkpoint.sha256"
(cd "$D/lfm" && shasum -a 256 -c "$S/checkpoint.sha256")
"$P" -IB "$S/pilot.py" baseline "$D/lfm" "$D/run"
"$P" -IB "$S/pilot.py" smoke "$D/lfm" "$D/run"
"$P" -IB "$S/train.py" "$D/lfm" "$D/run"
"$P" -IB "$S/export.py" "$D/lfm" "$D/run" "$D/records"
python3 -IBS "$S/recount.py" "$D/records"
```

The inference and training scripts use local files with Hub access
disabled. They check package versions and all eight checkpoint files.
PyTorch uses the reference causal convolution on this device. All
prompts are left padded within a batch; logits come from a full
forward pass without a cache. Sampling uses a CPU generator and FP32
logits. The recommended and warm arms apply the repetition penalty
to non-padding prompt and response IDs before temperature and top-k.
Each training run starts from the same base. A completed arm can be
reused on restart with the same code and run directory.

The [export](export.py) requires a new destination. It reloads every
adapter on a fresh base, checks the entire development output under
both decoders, and verifies that the saved vocabulary pieces reconstruct
every reply. Training logs include four draws per prompt in order;
an EOS ends the scored sequence even when other members of the batch
keep generating. The evaluation CSV has two frozen loads, each with
three decoding runs and a derived cap, plus two decoding runs per
trained adapter. The training and evaluation records include elapsed
seconds. Runs on a different MPS stack may give different floating
point results. Compare the new recount with the published one; keep
the original records intact.
