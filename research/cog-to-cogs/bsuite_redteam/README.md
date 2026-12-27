# When one bit of feedback is wrong

**A missing report cost one episode. A misdirected report cost every
subsequent win.** The difference was whether the recipient could try
the same choice again. In Memory Chain a wrong reply remained revisable.
In Deep Sea the recipient could permanently close its square.

We tested a second design that remembers a rejection and waits for
confirmation on the next visit to that address. It withstood all the
single false signals we delivered. It also doubled the failures needed
to learn from clean feedback. Two consecutive false signals still fooled it.

These are separate diagnostics on the [Memory Chain](../memory_len/README.md)
and [Deep Sea](../deep_sea/README.md) histories frozen at `01a512b`.
The public experiments and scores are unchanged. Neither circuit is part
of the language model or the default application.

[First plan](PLAN.md) · [Live interventions](probe.py) · [Second plan](CONFIRM.md)
· [Confirmation circuit](confirmed.py) · [Live comparison](confirm_trial.py)
· [Engineering checks](ENGINEERING.md)

## Memory Chain: can truthful feedback undo a false loss?

Yes. At all 23 lengths, the original learner missed episode 1, learned
to answer 1 for `+`, and already answered 0 for `−`. The first four
signs were `+++−`. We changed the feedback on the next occurrence of
one sign per run. The environment still awarded a win. The switches
received a loss. All conditions used the same first 16 episodes.

| Loss signal substituted for a win | True errors, original learner | True errors, confirmation learner |
|---|---|---|
| None | 1 | 1, 2 |
| Episode 5 (`+`) | 1, 7 | 1, 2 |
| Episode 6 (`−`) | 1, 9 | 1, 2 |
| Episodes 5 and 7 (`+`) | Untested | 1, 2, 8, 10 |
| Episodes 6 and 9 (`−`) | Untested | 1, 2, 14, 15 |

The entries are **episode numbers**. Each row repeated at every length.
The original learner toggled the addressed reply on a false loss, then
toggled it back on the next real error. All [46 original fault runs](memory_len.json)
and [115 confirmation runs](confirmed_memory_len.json) ended with both
replies correct. The 23 lengths share one sign history.

## Deep Sea: what did the receiving specialist actually learn?

The public sweep recorded 224,031 reports. Of these, 17,913 changed a
choice, including 295 that corrected button 0 on the eventual winning
route. We selected **all 295** from the clean records, including 274
first visits. Each treatment started blank. This selection measures
the consequences of known corrections. It gives no frequency of faults
in ordinary operation.

1. **Omit the legitimate report once.** The histories matched up to
   delivery. Observations, rewards and actions then agreed through the
   input at the recipient's next decision. In 295/295 pairs the recipient
   chose button 0 instead of 1 and the first win came one episode later.
   All 21 previously tested omissions reproduced their original trace
   digests. The other 274 were new interventions.
2. **Deliver a true report about the wrong square.** Allow the original
   correction. On the first winning episode, the same recipient now
   chooses button 1. For just the next frame, read the exhaustion bit of
   the original sender instead of the square actually reached. Both are
   in the same row. Keep the observation, action probe, reward and
   recipient intact. Restore the wire immediately.

For example, on the 10×10 board, (8,8) reached the exhausted (9,7) in
episode 76. In episode 77 it chose button 1 and reached (9,9). Reading
(9,7) at that instant falsely implicated button 1. The agent still won
episode 77: the correct action had already happened. It lost episodes
78 through 88.

The [295 redirected histories](deep_sea.json) all showed a live report,
a change and a closure in the fault frame. All won that episode and
lost all **3,245** subsequent episodes observed. We counted **3,540**
button changes over the 12-episode windows, including the 295 initial
closures. The original swapped control delivered zero reports.

**Why the loss persists.** In these selected cases the required button
is 1. Rejecting it changes the button to 0 and sets the closed flag.
The [circuit](../deep_sea/AUDIT.md#how-does-a-report-find-the-right-specialist)
prevents further changes at a closed square. Any winning path must
visit this very square and use button 1. Thus no later episode can win
under these rules. This last statement follows from the wiring and
geometry; the observation window itself was finite.

## What does a second observation buy?

One added switch and its arrival tap per address remember a tentative
rejection. A second rejection for that choice commits a change and clears
the bit. A non-rejection at the same address clears it without committing.
Visits elsewhere leave it alone. This is a supplied learning rule.

In clean Deep Sea, each original failed episode took exactly two attempts.
The first visit set the tentative bit at the one open choice that could
change. The next attempt followed the same route and confirmed the
rejection. Dropping the first attempt of each pair and repeating the
winning episode reproduced every byte of the original linked histories.
Across the 21 grids, **38,088 failures** led to the same **19,044**
button changes. The 50×50 first win moved from episode 2,378 to 4,755.
We recorded through 11 episodes past each first win; we did not score
a new public sweep.

We copied the whole packed circuit at the specified episode boundaries
and used the upstream deterministic environment's episode reset. Each
of the 295 cases had three separate continuations:

| Intervention | Observed outcomes | Button changes | Actions differing from clean |
|---|---|---:|---:|
| Omit the second legitimate report | Recipient chose 0, 0, 0, 1 in every four-episode run | 295 | 873 |
| Redirect on the first win only | 3,540/3,540 wins | 0 | 0 |
| Redirect on the first two wins | 590/3,540 wins; all 2,950 later episodes lost | 1,770 | 30,464 |

The omission cleared the tentative bit. Two fresh observations were
needed to change the choice. Only 12 of those short continuations saw
a win, all in episode four. The other 283 ended before a win. The
[906 recordings](confirmed_deep_sea.json) comprise 21 clean runs and
885 continuations. `first` is one-based within that recording.
`different_actions` compares buttons at equal episode and step offsets;
after paths diverge the locations can differ.

| Logical resources | Original sites / copies / ticks per frame | With confirmation |
|---|---:|---:|
| Memory Chain | 8 / 10 / 15 | 12 / 22 / 18 |
| Deep Sea, 10×10 | 1,619 / 1,606 / 33 | 1,819 / 2,206 / 34 |
| Deep Sea, 50×50 | 47,763 / 43,878 / 48 | 52,763 / 58,878 / 49 |

For `m = n²` and `K = 2^d` the smallest power of two greater than `m`,
confirmation takes `8m + 3 + 8(K−1)` sites, `17m + 4K − 6` copies
and `13 + 3d` ticks. The extra memory delays a commitment. It cannot
identify a consistently wrong sender or reopen a closed square.

## Integrity and limits

Both original recount commands accepted damaged recordings. They could
use the published results while ignoring a changed run summary, and
ordinary decompression accepted trailing bytes. The Memory Chain recount
also accepted a missing log row and empty run cues. The [shared checks](../bsuite_audit.py)
now pin the published inputs and results, compare run metadata and CSVs,
check the evidence file set and local manifest when present, require
one complete compressed stream of the right length and digest, and
reject disabled assertions. Upstream loader logs and plotting caches
are outside the evidence set. The C clock requires a requested cut to
reach a firing source with outgoing copies.

The [arithmetic replay](verify.py) and [confirmation replay](verify_confirmation.py)
rebuild the histories from cue visits, button mappings and local states.
There are **1,362 cases and 1,657 traces**: the first 295 Deep Sea cases
each contain both an omission and a misdirection. The replays use neither
`bsuite` nor the site clocks. The [tests](test_redteam.py)
also compare the confirmation clock with the archived site interpreter
on all 20,480 Memory Chain field/input combinations and compare both
Deep Sea designs on 3,200 frames, including redirected and cut inputs.
The checks share source data with the live runs. Independent replication,
new task families and adaptation to changing transitions remain open.

**Recording correction.** The initial confirmation runner inherited
the original one-byte orientation field. It stopped on the first length
with `ValueError: byte must be in range(0, 256)` before saving any trial.
We preserved the failed runner and manifest locally, widened the field
to two little-endian bytes, and froze the corrected runner before the
comparison. The [plan](CONFIRM.md) and circuit stayed fixed. The original
manifest digest was `e70760e45378f55a30b9086daed8e6b847846870613294a26b343925cc79a80c`.

## Reproduction

From the repository root, with Python 3.9 or later and assertions enabled:

```sh
S=research/cog-to-cogs
P=$S/bsuite_redteam
(cd "$P" && shasum -a 256 -c inputs.sha256 confirmation.sha256 stages.sha256 reader_clock.sha256 audit.sha256)
python3 -IBS -m unittest discover -s "$P" -v
```

The separate [C reader diagnostic](ENGINEERING.md#which-clock-belongs-to-which-bus)
in the suite skips if `cc` is unavailable. The circuit tests need only Python.

The diagnostic compiles the **current** reader. Its three manifests
(`stages`, `reader_clock`, `audit`) now cover the reader repairs, the
shared count vocabulary and the tool dictionary. The probes, cases and recorded measurements
are unchanged. To reproduce the original build, use the original sources
and manifests together in a temporary directory:

```sh
D=$(mktemp -d)
git archive c4098f07869cf11db421deb7536bf106ccd5bcf9 research/cog-to-cogs research/memory | tar -x -C "$D"
(cd "$D/research/cog-to-cogs/bsuite_redteam" &&
  echo "daa55a4f368e4d6a8ccc582b58a4b9ca24eb145589892ae9028d7d590ea8840b  audit.sha256" | shasum -a 256 -c - &&
  shasum -a 256 -c audit.sha256 stages.sha256 reader_clock.sha256 &&
  python3 -IBS stages.py)
```

For live runs, follow the two upstream setup and sweep instructions:
[Memory Chain](../memory_len/README.md#reproduction) and
[Deep Sea](../deep_sea/README.md#reproduction). Save the first `D` as
`CHAIN` and the second as `SEA`. Use their separate environments.

```sh
P=research/cog-to-cogs/bsuite_redteam
R=$(mktemp -d)
"$CHAIN/env/bin/python" -IB "$P/probe.py" memory_len "$CHAIN/bsuite" "$CHAIN/output" "$R/memory_len"
"$SEA/env/bin/python" -IB "$P/probe.py" deep_sea "$SEA/bsuite" "$SEA/output" "$R/deep_sea"
python3 -IBS "$P/verify.py" "$R"
"$CHAIN/env/bin/python" -IB "$P/confirm_trial.py" memory_len "$CHAIN/bsuite" "$R/confirmed/memory_len"
"$SEA/env/bin/python" -IB "$P/confirm_trial.py" deep_sea "$SEA/bsuite" "$R/confirmed/deep_sea"
python3 -IBS "$P/verify_confirmation.py" "$R/confirmed"
python3 -IBS "$P/damage.py" "$CHAIN/output" "$SEA/output"
```

The last command uses `cc` and damages only temporary copies. For the
original local recordings set `R=build/cog-to-cogs/bsuite_redteam` and
run the two verification commands. From each evidence directory,
`shasum -a 256 -c SHA256SUMS` also checks the original compressed bytes.

| Directory | Evidence files | Uncompressed trace bytes | SHA-256 of local manifest |
|---|---:|---:|---|
| `$R` | 638 | 327,612,204 | `24101dc521ddd97cc250f41ac12950683867c60fe67ef3060ebdd28a01d7f150` |
| `$R/confirmed` | 1,023 | 20,967,204 | `1e938f5106a20e6bea69e17551368c041553ae9ebf4a414edb2561296a7c399f` |
