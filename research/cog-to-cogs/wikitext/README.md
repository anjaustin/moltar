# WikiText-2: trained switching-fabric language model

The checkpoint uses the [Speaker](../language/speaker.py) and
[per-row Order](../language/order/ordered.py) circuits with the complete
`train` split of [Salesforce/wikitext, wikitext-2-raw-v1](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1).
The [reader](data.py) checks the three published file hashes. Each record
keeps its original UTF-8 bytes, including leading spaces and newlines.
Empty rows are included. Each row ends with the existing END signal.

## Use the saved checkpoint

From the repository root, generation needs only Python 3.12 and the
checkpoint. The prompt is literal, including the leading space in this
example. The output includes the termination status. Only `end` is a
natural completion. Repeating a complete deterministic state proves a
cycle. A missing address or conflicting suggestions also stop generation.
There is no token limit.

```sh
W=research/cog-to-cogs/wikitext
B=build/cog-to-cogs/wikitext2
python3.12 -IBS "$W/predict.py" "$B/full" --prompt " The history of"
```

`speaker.sqlite` stores the learned separator, unit spellings, counts,
frequency winners and direct and transferred associations. `order.json`
stores the learned first/last policies. Keep `trained.json` and
`order-trained.json` beside them; the loader verifies the checkpoint
and source hashes. `validation.json` records validation counts and the
first three continuations prompted with eight words. The official test
split is reserved.

## Reproduce training in a new directory

```sh
W=research/cog-to-cogs/wikitext
B=build/cog-to-cogs/wikitext2
uv venv --python 3.12 "$B/replay-env"
P="$B/replay-env/bin/python"
uv pip install --python "$P" pyarrow==20.0.0
"$P" -IB "$W/train.py" "$B/dataset" "$B/replay"
"$P" -IB "$W/train_order.py" "$B/dataset" "$B/replay"
"$P" -IB "$W/predict.py" "$B/replay" --validation "$B/dataset"
```

Missing data files are downloaded by revision from Hugging Face. PyArrow
reads Parquet. The first pass fits the existing `learn` separator, vocabulary
and associations. The second presents exactly the same training records to
`Order.teach` with per-row policies. Inference uses the frozen tables.
Validation counts deterministic next-unit hits given each true prefix.
Whitespace, empty units and END are broken out from text. This model returns
a discrete prediction or a failure status; it supplies no calibrated
probability distribution for a perplexity score.

This is a Mac simulation. The original switch circuits implement the
learning operations. The host indexes and stores sparse registers and
schedules gate calls. To fit the corpus, the trainer chains two 17-bit
counters, groups observations by input address in their original order,
and releases each row's support masks after computing its associations.
It stores disjoint cue addresses as bit planes. The order pass replays each
row's pending latch inputs at read time. Free generation updates every
listening row immediately for cycle detection. Neither the language
study's tests nor Moltar's production model participate in training.

**Data credit:** WikiText, Stephen Merity, Caiming Xiong, James Bradbury
and Richard Socher, *Pointer Sentinel Mixture Models* (2016). Text by
Wikipedia contributors. The [dataset card](https://huggingface.co/datasets/Salesforce/wikitext)
lists [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and
GFDL. The local model stores derived counts, spellings and associations.
