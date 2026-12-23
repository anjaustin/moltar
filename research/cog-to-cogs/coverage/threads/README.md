# Why measure two and three threads separately?

The 32 cabin requests at the start of [trial 2](../README.md) took a
median 11,944.927813 ms on the Motorola. We had preserved the earlier
three-thread configuration on CPUs 6–7 for those cases. The draft was
only two to four tokens. Retrieval took a median 579.129846 ms.

The [separate control](PROTOCOL.md) used the same final phone binaries,
checkpoints, inputs, greedy sampler and 2,048 context positions in both
conditions. The only changed inference setting was `-t`, which sets both
batch and generation threads. ColBERT uses two threads in either condition.
The phone ran each request in a new process. We reversed the order of the
two conditions on alternate pairs.

**Two threads finished earlier in all four matched pairs.** Each line gives
the full strict stream time from POST through the parsed result, in ms.

| Trial 2 case | Draft tokens | Two threads | Three threads | Two minus three |
|---|---:|---:|---:|---:|
| 0 | 3 | 1,511.609458 | 15,501.225792 | −13,989.616334 |
| 3 | 4 | 1,441.398500 | 19,068.366542 | −17,626.968042 |
| 18 | 2 | 1,476.113833 | 11,835.830917 | −10,359.717084 |
| 25 | 2 | 1,406.967625 | 11,913.493542 | −10,506.525917 |

The median paired completion change was **−12,248.0711255 ms**. The native
chat interval changed by −12,248.220347 ms, retrieval by −2.9716535 ms and
the transport residual by −0.2872485 ms. These are separately calculated
paired medians and need not add up. The delay is inside the native call.
The measurements do not identify which runtime or scheduling operation
caused it. The [Android launcher](../../../memory/moltar_boot.sh) already
requests two threads. We kept that default.

## Delivery and fidelity

Median milliseconds. The residual is completion minus native chat plus
timed writes per request. Startup, status, ticket and shutdown are excluded.

| Path | Requests | First parsed text | Complete | Native | Retrieval | Residual |
|---|---:|---:|---:|---:|---:|---:|
| Two, strict stream | 32 | 1,445.159188 | 1,445.250229 | 1,441.9753465 | 557.9264995 | 3.8378255 |
| Two, strict stream, matched subset | 4 | 1,458.6693125 | 1,458.7561665 | 1,455.749808 | 554.635231 | 3.670415 |
| Three, strict stream | 4 | 13,707.2379375 | 13,707.359667 | 13,703.680039 | 558.600808 | 3.687084 |
| Two, shadow stream | 4 | 1,429.1009165 | 1,461.3573745 | 1,458.185269 | 556.841231 | 3.1388105 |
| Two, strict JSON | 4 | — | 1,458.8701875 | 1,454.9515 | 554.8276925 | 3.9186875 |

The second row is part of the first. At two threads the median paired
delay from shadow to strict was 33.1241665 ms for first text and
6.198146 ms for completion. In the historical comparison all 32 two-thread
strict streams finished earlier than in trial 2, with a median paired change
of −10,543.094 ms. That comparison also changes the binary and collection
time. Only the four matched pairs isolate the thread setting here.

All 44 requests matched the earlier prompt IDs, sampled tokens through
EOG 7 and complete draft. All 40 strict requests matched the earlier
strict answer, decision, source IDs and saved bytes. Shadow sent and
stored the original draft. Cases 18 and 25 still generated “Vela”;
the checked replies were “Beech” and “Ash”. This test adds no new grades.

The Motorola ran as shell UID 2000 at thermal status 0, with a battery
temperature reading of 28.0 °C before each request. The cleanup record
accounts for 613 staged files and all 44 V3 snapshots among 746 files
removed, plus the owner marker. The original directory listing, forwards,
services, power settings and governors matched after cleanup.

## Reproduction

Run `python3 -IB research/cog-to-cogs/coverage/threads/table.py` from
the repository root to check [the compact measurements](elapsed.tsv).
Columns after `tokens` are nanoseconds. JSON has no separate first delta;
the table uses zero for that field. The earlier comparison uses
[the original phone results](../answers.jsonl).

Verify `build/cog-to-cogs/coverage-threads-evidence.zip` against its
SHA-256 companion before extracting. In `moltar-coverage-threads/`:

```bash
set -eu
S=research/cog-to-cogs/coverage/threads
python3 -IB "$S/bundle.py" check
python3 -IB "$S/timing.py" check build/cog-to-cogs/coverage-threads
python3 -IB "$S/table.py" raw
```

The freeze is `92f85e4c1c1841712f7adf05e3bd4c1eadba61070109d402490c21b32b746332`,
the 600-file input manifest is `a76acac08166ede0befa3ef18eaf690c19d3aa52cb06138b241d72e03874b53a`
and the records lock is `b53589931b7d4ebd78b17b1d349f17312bfb3d0f7e5a9b97d25569a6555be079`.
The [collector](timing.py) needs the sealed trial 2 data, the final
inventory regression freeze and its exact build. For a new run keep
the same tree layout, owner checks and checkpoint verification as in
the [inventory procedure](../limits/README.md#reproduction). Use a new
output directory and the authorized device as the sole attached handset:

```bash
S=research/cog-to-cogs/coverage/threads
R="$LAB/new-thread-run"
python3 -IB "$S/timing.py" prepare "$R" "$L"
python3 -IB "$S/timing.py" phone "$R" "$L" "$SERIAL"
python3 -IB "$S/timing.py" seal "$R"
```

New results remain separate. The compact table and archive checks pin
the original records.
