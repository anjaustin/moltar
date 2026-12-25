# Check the learned preference

## From a clean checkout

Use Python 3.10 or later with assertions. The following checks run offline,
use only the standard library and do not contact a phone.

```sh
P=research/cog-to-cogs/lfm2/choice
python3 -IBS "$P/../recount.py"
python3 -IBS "$P/finite.py"
python3 -IBS "$P/proof.py"
python3 -IBS "$P/observed.py"
python3 -IBS "$P/transfer.py"
```

The first command recounts the existing reader outcomes. The second
exercises all input pairs of the 13-bit comparator and all 16-bit
addresses (two match flags and two seven-bit length observations).
The 7-bit words are sufficient for the longest *observed* complete or
failed reader output in these recordings. They do not limit generation.
An out-of-range observation fails the replay.

The third command runs the switch arithmetic from blank for each of
the four values of the unknown pair of match bits. It checks all 745
rotations of the differential feedback, the checkpoint and commitment
hashes, and enumerates all binary policies with independent integer
arithmetic. The `bounds/` inputs omit stories, questions, answers and
model parameters:

* `withheld.jsonl`: zero-based training conversation index, two completion
  flags, two exact-reward bits, a request flag, two match flags (null
  when the draft was unnecessary or at row 6734), and both candidate lengths.
  The span reader is first in each pair.
* `validation.jsonl`: zero-based validation conversation index, both
  match flags, both lengths, a flag for a story absent verbatim from
  training and the original CoQA source. The switch receives only
  match flags and lengths. The source and overlap flag are for reporting.
* `matrix.json`: the previous experiment's sealed comparison matrix.
  The first two integers of row `i` are bit masks: bit `j` tells whether
  the corresponding candidate for question `j` occurred in draft `i`.
  This lets replay substitute each other draft without the original text.
* [Outcomes](../archive/outcomes.jsonl): the previous complete-answer
  grades and F1 values, accessed after reproducing the sealed choices.

The fourth command verifies a separate replay using only 745 completed
drafts. It omits row 6734 altogether. The last command repeats the
source control. For each of the five
CoQA sources, it withholds that source's entire feedback stream from
the switch and applies the resulting table to the corresponding 100
validation questions. The original underlying readers are unchanged.
`transfer/sources.json` maps each training row to a source. It was
extracted using only the story and source metadata, with a check for
verbatim overlap across sources.

Each table entry is 0 for the span reader and 1 for the answer-only
reader. Match order is neither, left only, right only, both. Within
each joint entry, the three length comparisons are equal, left shorter,
right shorter. The portable check starts after the words have been
matched; reproducing the match flags and the availability diagnostic
from text requires the local run.

## Original local recordings

From the repository root use the pinned Python 3.12 environment with
PyArrow, the [frozen LFM2 archive](../README.md#reproduce), and the
[corrected CoQA recordings](../../integration/dialogue/direct/README.md#reproduce)
including the `cells` replay. `LAB` must name the verified original
native model directory with `LFM2-350M-Q4_0.gguf` and `native-build/bin`.
The original native executables and their absolute-path locks are
machine-specific. The recorded `step` uses two CPU threads. The
collection runs three separate processes by default.

Use the original failed and recovery directories as **read-only** inputs.
Use fresh output paths. These commands require no new model calls.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/lfm2/choice
O="$B/lfm2-conditional-repeat"
R="$B/lfm2-bounds-repeat"
"$P" -IB "$D/certificate.py" train "$B/lfm2-train-01" "$B/lfm2-train-02" "$O"
"$P" -IB "$D/certificate.py" score "$O"
"$P" -IB "$D/spans.py" "$O" "$O/spans.json"
"$P" -IBS "$D/proof.py" record "$O" "$B/lfm2-reader-01/whole-01/outputs.json" "$R"
"$P" -IB "$D/observed.py" record "$R/observed.json"
diff -r "$D/bounds" "$R"
"$P" -IB "$D/transfer.py" record "$R" "$B/lfm2-source-repeat"
diff -r "$D/transfer" "$B/lfm2-source-repeat"
```

The original `collect.py DEST "$LAB"` encountered the short-context
assertion. `recover.py FAILED NEW_DEST "$LAB"` is locked to that exact
failure, including native hashes. Fresh logs can change receipt hashes.
`natural.c` compares the original and full contexts through their common
prefix and requests the model's own end. If a complete 746-draft seal
is available, the independent full-data path is `learn_choice.py train
CAPTURE NEW_RUN`, `learn_choice.py predict RUN`, `score_choice.py RUN
NEW_EXPORT` and `check_choice.py EXPORT`. These require the pinned
interpreter except for the final check. The published four-case proof
does not depend on a completion for row 6734.
