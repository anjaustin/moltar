# Reproduce the feedback analysis

From the repository root with Python 3.9+ and assertions enabled:

```sh
F=research/cog-to-cogs/semantic/feedback
python3 -IB -m unittest discover -s "$F"
python3 -IB "$F/compare.py"
python3 -IB "$F/compare.py" --replay
```

The default [comparison](compare.py) reads the Motorola `limit-0`
record in `build/cog-to-cogs/semantic-red-evidence.zip`. An explicit
path to that ZIP is also accepted. Without an archive use `--replay`.
It rebuilds the unchanged standalone context reader in a temporary
directory, runs the original controlled phase on the host and checks
its observation digest. This path requires `make`, a C compiler and
zlib. The tests use it when the archive is absent. Neither path uses
DROP, a model or a connected device.

Both paths check the original phase against the [frozen inputs](../redteam/REPRODUCE.md).
The [tests](test_feedback.py) check the [analysis manifest](inputs.sha256)
and compare the complete export byte for byte with [results.json](results.json).

| Object | SHA-256 |
|---|---|
| Original `limit-0` input and reference phase | `89762b41cad46b08ec287474265c186ced757a788b75080e162157bb60efdea8` |
| Original `phone/limit-0.json` | `0297a2aae2150dfd81e41990320d9a07e31fe0299b109bd6b10cc409dd1e592c` |
| Corrected `inputs.sha256` | `ea57c911f51df05bc85b31a123a9b7fdeb1dbd3a5a0344beba4f0a270d5b3077` |
| `results.json` | `95fddc39bbb19a522a593a8b86a1c8931634499624a7889574b3cc88f254059e` |

## How to read the export

* `prior` reproduces the earlier stopping and one-request calculations.
  `calibration` gives the scores for switching on neither bit (`00`),
  only on one (`01`), only on zero (`10`) and on both (`11`).
* The arrays under `g0` count proved decisions at budgets 0 through 8.
  `four` counts all combinations for the donor and random comparisons.
  `fixed_plays` lists the chosen IDs. `loss_range` varies the fixed
  choice among all ties. `reads_to_proof` sums over all 256 outcomes.
* In `messages` a key of `13` permits a one-bit message immediately
  after reads 1 and 3. `any` permits an encoder that knows the actual
  prefix to choose what to send. It cannot see the remaining rulings.
* `all_four` sums four-read outcomes over the 100 inventories.
  `lower_band_sizes` counts how many logs have each number of plays
  below 30 yards. `rank_splits` uses only `g0`, splitting its distances
  by rank. A key of `7` puts seven plays in the lower band.

## Why the maxima are checkable

**Proof.** The [answer engine](loop.py#L45) emits a decision and a
bit mask of observed witnesses. The [reference](loop.py#L96) evaluates
each complete world directly. For every partial state, collect the
possible reference answers over all unobserved rulings. Require a proof
exactly when this set has size one. Recheck using just its cited rows.
Under these two rules an exact answer always has such a common proof.
This relies on a complete fixed inventory, independent rulings and
correctly assigned bands. It does not test free-text extraction.

**Fixed and adaptive selections.** For a fixed budget, compare every
subset of that size. With stopping, also minimize over single orders:
each read costs the number of cases still undecided at the preceding
prefix. A [separate test](test_feedback.py#L92) tries all 40,320
permutations. For the [adaptive maximum](loop.py#L149), each possible
next play splits the consistent worlds into two disjoint sets. Sum the
best attainable counts in the children at one fewer read, then maximize
over all uninspected plays. Already proved states contribute every
remaining completion. For minimum acquisition cost, pay one read per
still-possible world and add the minimum child costs. A proved state
costs zero further reads. These optima use no unseen labels at run time.

**Restricted communications.** At a fixed number of reads from each
band, all remaining members within a band are interchangeable for
these questions. For **both**, one flag per band records whether it
has a counted witness. For **either**, use void witnesses and reverse
the final decision. The [search](loop.py#L189) represents a possible
routing tree by its four continuation scores, one per flag combination.
The receiver knows which actions it requested, but may not know the
flags. It must use the same tree for histories it cannot distinguish.

At each step try either available band. Without a message the receiver
uses one continuation across both outcomes. With a message try every
pair of continuation trees, one per bit. For the raw channel the ruling
selects the tree. For local feedback the queried component's settled
status selects it. For an unrestricted one-bit encoder take the better
of those two trees at each **observed** state. Each tree is scored over
all still hidden outcomes, so the encoder never chooses separately for
unseen completions. Sum the two outcome counts. Prune a tree only when
another scores at least as well for every flag combination. This
preserves the maximum total; retention of individual answers is checked
separately for the actual policy.

The [timing tests](test_feedback.py#L101) also compute a more generous
bound revealing the entire observed prefix at each permitted time.
For a single message they explicitly enumerate each prefix and every
pair of fixed suffixes. A one-bit message after read 2 achieves 160;
revealing both previous readings then permits 176. The two models
coincide for all other tested message schedules.

**Disconnected feedback.** For each donor, apply its schedule to
every target, leaving the target's proof inputs intact. Summing the
number of targets each prefix solves gives the same result as the full
Cartesian product. The [direct cross-check](test_feedback.py#L76)
performs the product and checks that the opposite-goal control has
the same schedule frequencies. The programmed switch keeps reacting to
local status through read 4 even when the global proof arrived early.
My first separate cross-check stayed in the second band after proof.
It agreed on the 192 current-case successes, but gave 27,648 donor
successes (108 per 256) instead of 29,696 (116 per 256). Matching the
entire schedule reproduced 29,696. Both conventions are in the test;
the recorded comparison uses the original switch throughout.

All computations and checks were authored by the same AI. Recounting
by a different algorithm checks arithmetic, and replay checks the
inventory. Independent replication remains outstanding.

## Enumeration correction

The first archive run on Python 3.9.6 and first local replay on Python
3.12.15 both stopped during the initial six-item proof check, before
selecting a switch or exporting results. The original `loop.py` had
SHA-256 `77f3dd7f29d707b2d86ff46ab72714e4c37663fab94f8e6965576c05fbaab6d8`.
The first `inputs.sha256` had SHA-256
`fe32bc0432e72d3a113494f347ad25eb31f458594a5348e40c68ec544a422eb9`.

```text
File "loop.py", line 128, in certificates
    assert possible.cache_info().currsize == 3**size(full)
AssertionError
```

The entire original `subsets` function was:

```python
def subsets(mask):
    while True:
        yield mask
        if not mask:
            return
        mask = (mask - 1) & mask
```

I used the progressively smaller subset as its own allowed set.
For `0b11` this visits 3, 2, 0, skipping 1. The original cache held
8 of 9 partial assignments for two plays, and 256 of 729 for six.
The [correction](loop.py#L17) retains the original allowed mask and
steps a separate variable. No other analysis code or protocol changed.
Both Python versions matched all 9, 729 and 6,561 states against direct
enumeration for two, six and eight plays before the corrected comparison.

A separate calculation on the stored M4 rows ran alongside the failed
attempt. It grouped complete assignments by directly visible replies
and searched over the remaining play IDs. It found 144 fixed and 192
adaptive decisions at four reads and a minimum of 1,154 reads to answer
every case using a fixed order with stopping. Those figures were known
at correction time. The corrected [input manifest](inputs.sha256)
retains the original design. This is an exploratory calculation.
