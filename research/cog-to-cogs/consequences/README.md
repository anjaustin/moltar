# Can earlier observations change a later prediction on WikiText?

**Yes, but the first combined learner lost 1,839 correct predictions.**
The follow-up [learned attention circuit](attention/README.md) gained 2,512
over the same local control. Both produced more cycles than the control.

[Plan](PLAN.md) · [Switch compiler](build.py) · [Simulator](fabric.cpp) ·
[Measurements](results.json) · [Reproduce](#reproduce)

## RAW — the original failure

In the [previous learner](../plasticity/README.md), 1,065 generations
ended in `was a member of the genus .` and newline. The problem survived
access to a longer history. [Recounting the actual training contests](trace.py)
found:

| Input ending | Visits | Different outcomes | `genus` | Both alternatives wrong | Decisive contests |
|---|---:|---:|---:|---:|---:|
| `member of the` | 142 | 119 | 5 | 140 | 1 |
| `a member of the` | 96 | 83 | 2 | 95 | 0 |
| `was a member of the` | 14 | 14 | 0 | 13 | 0 |
| `he was a member of the` | 3 | 3 | 0 | 2 | 0 |

The one decisive contest was at training row 29,632, position 45.
`genus` beat `first`. The three longer examples starting with `he` had
already occurred, in rows 1,795, 6,704 and 15,381. The stored outcomes
were `star`, `Grand` and `cathedral`. No later visit taught the longer
address to reconsider that shorter route.

## NODES — two kinds of delayed response

We trained a fresh local learner on all 36,718 rows of Salesforce
WikiText-2 raw. Its two support files, forecast log and model matched
the earlier controlled run byte for byte. The new learner received only
the training tape and signals derived from it. Both pathways share that
local forecast, committed before the outcome arrives.

* **Matching inputs.** Follow the local bank's history links backward
  from each recorded outcome, then compile forward paths. A distinction
  at the first input can persist through later matching inputs. A path
  needs at least three inputs and two observations. Its response uses
  the most frequent outcome, breaking ties by support after the last
  input, then earliest observation. The longest eligible path can replace
  an unsupported proposal if its response occurred twice or the incoming
  proposal differs from the last input's frequency winner. This covers
  allocated addresses only: a unanimous suffix stops further subdivision.
* **Across a gap.** A previous external input can prepare a response to
  a later input in the same row, with at least one intervening unit.
  The [nine-switch board](../write-control/README.md) for
  that particular answer competes against the local forecast. Its response
  must appear in multiple rows, win more contests than it loses, have
  more observations than the local hit count, and be selected by the board.
  Among eligible connections the most wins, fewest losses, then earliest
  launch decide. The matching pathway reviews the resulting proposal.

The 2,136,211 training events yielded 554,937 forward states, 304,085
responses and 586,437 gap connections. Of the latter, 436,759 had just
one decisive win. The gap proposals already lost during training:
58,631 gains versus 81,940 losses when measured before each outcome.
These counts include END and whitespace.

This is a sparse host simulation of switch circuits. The designer supplies
the history access, launch and selection rules. The data determine the
addresses, counts, orientations and proposals. The host manages indexing,
storage, path compilation, scheduling and cycle detection. This does not
implement the minimum-state procedure from the [complete binary
curriculum](../state-discovery/README.md). Natural text supplies incomplete,
sometimes conflicting evidence about what follows an input.

## REFLECT — one frozen model, four readouts

The [original validation scorer](../plasticity/evaluate.py) used all 3,760
rows. The two delayed connections can be disconnected independently. The
primary comparison is both connected versus both disconnected.

| Connected | Correct / 213,886 nonblank | Gains | Losses | Net | END / 1,893 | Cycles | Exact body / 1,730 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Neither | 39,531 | — | — | — | 1,892 | 1 | 0 |
| Matching | 39,762 | 636 | 405 | +231 | 1,821 | 72 | 0 |
| Gap | 35,954 | 5,896 | 9,473 | −3,577 | 1,103 | 790 | 0 |
| **Both** | **37,692** | **5,954** | **7,793** | **−1,839** | **1,557** | **336** | **0** |

The 69,885 changed decisions in the combined learner included 58,743
where the gap proposal survived review (5,307 gains and 7,255 losses).
In 13,771 of those the winning source was outside the local bank's
87-input reach: 1,185 gains, 1,720 losses. On 175,349 letter-containing
targets in body rows absent from training, both pathways together scored
26,315 versus 27,898 with both disconnected.

### Same next two predictions, different third prediction

Validation rows 1,730 and 3,007 contained `come to the conclusion` and
`due to the fact`. Both the local and combined learners correctly
predicted `to`, then `the`, as the actual inputs arrived. The local
learner then predicted `north` in both. All six local training contests
after `come to the` and all 193 after `due to the` had two misses.
The new paths retained their observations:

| Path | Leading outcomes | Support after `the` | Learned response |
|---|---|---|---|
| `come to the` | `conclusion` 2, `Carnegie` 2 | 22, 6 | `conclusion` |
| `due to the` | `fact` 6, `presence` 6 | 102, 67 | `fact` |

Exchanging the three-input paths in the [arithmetic replay](trace.py)
exchanged the answers with gap input disabled. With the gap input active,
one incoming proposal was `German`, which actually followed `due to the`
in training. That path accepted `German`. The other rejected `Church`
and selected `conclusion`. The path alone did not determine both outputs.

The example is unusual. The post-score trace groups different rows with
different known preceding inputs, the same two known inputs predicted
correctly by both readers, and the same available local third prediction.
Among 283,837 overlapping pairs with different known nonblank third
targets, the combined reader separated 137,109 and got both right on 126.
Among 11,365 pairs with equal targets it separated 1,012; both were
correct on 10,136 versus 10,772 locally. These pairs reuse positions.
They are diagnostic counts, not independently sampled trials.

### One connection can help or hurt

* **Row 203, position 109.** `Mississippi` appeared 97 positions before
  `New`. The combined reader chose `Orleans`. Suppressing only connection
  271236 in replay restored `York`. All three training visits had yielded
  `Orleans` while the local forecast was `York`.
* **Row 159, position 122.** `site` appeared 117 positions before
  `Historic`. Connection 243930 displaced `Places` with `Site`.
  Suppressing it restored `Places`. The training history `of Historic`
  led to `Places` on all 24 visits. That unanimity meant no longer local
  address was needed. The three-input minimum made the review silent.

## SYNTHESIZE — remembering versus deciding relevance

Free generation freezes both the observed prompt and its local forecasts.
The simulated continuation advances privately; generated units never train
a bank, enter the forecast input or start new gap connections. Projected
matching paths are distinguished from paths starting on prompt inputs.
After the first emission, 6,344 decisions differed from the local proposal
through a path starting on the prompt, across 1,402 responses. A recurring
ending still appeared: 198 responses ended `to arrive in the United States .`
and newline. The 62 exact completions contained no letter or digit.

All four readouts use this new generation clock, which explains why the
disconnected free results differ from the earlier controlled run. The
disconnected reader repeated the old `genus` ending 1,069 times. Exact
cycles are failures. The key includes the observable suffix and its origins
plus launch maturity; after two emissions the pending gap registers are fixed.
No length setting or forced END was used.

The [next learner](attention/README.md) learns how much to trust these
signals when other evidence competes with them. This failed run remains
sealed and separately reproducible.

## Reproduce

Use the [pinned data and environment](../wikitext/README.md), the original
[audit](../wikitext/redteam/README.md) and the archived
[controlled run](../plasticity/README.md). The earlier recordings are
needed for paired scoring. Use fresh output directories:

```sh
B=build/cog-to-cogs
W=research/cog-to-cogs/consequences
D="$B/wikitext2/dataset"
P="$B/wikitext2/env/bin/python"
R="$B/wikitext2-consequences-reproduction"
"$P" -IB "$W/../plasticity/stream.py" "$D" "$R/tape"
"$P" -IB "$W/build.py" "$R/tape" "$R/run"
"$P" -IB "$W/score.py" "$D" "$R" "$B/wikitext2-plastic" "$B/wikitext2-red" "$R/eval"
"$P" -IB "$W/recount.py" "$R" "$R/recount.json"
"$P" -IB "$W/reconstruct.py" "$D" "$R" "$R/reconstruction.json"
"$P" -IB "$W/trace.py" "$R" "$R/trace.json"
"$P" -IB "$W/collect.py" "$R" "$B/wikitext2-plastic" "$B/wikitext2-red" "$R/verified"
```

The local training process took 10.198322708 seconds and delayed learning
17.870700916 seconds, excluding tape preparation and compilation. Peak
resident sizes were 1,480,015,872 and 540,622,848 bytes respectively.
`states.bin` adds 41,853,176 bytes. Python replay from earlier sources
matched 113,496,409 training reports and all retained connections. Recounting
the matching evidence and reading histories directly matched 890,288
validation decisions and 7,572 generations across the four readers.
These checks share the investigator. External replication remains open.

The verified local archive is `build/cog-to-cogs/wikitext2-consequences/verified/wikitext2-consequences.zip`
(71 entries, SHA-256 `2bfd23df80f1f4176e1b6caa48e9444f6f2f36fdb68e572434a1bda3803e693e`).
The official test split remains reserved. [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
configuration `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
WikiText by Merity, Xiong, Bradbury and Socher; Wikipedia contributors,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL.
