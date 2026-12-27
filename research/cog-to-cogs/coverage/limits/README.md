# When “some” changes the total

The [second trial](../README.md) had an untested boundary. Ask how many
fish there are, given one fish in total, some red fish and some large
fish, with no overlap. The old reader could repeat one as a supported
total. Each group needs at least one fish and the groups are disjoint.
Change only the total to two and there is one red fish. With a total of
three the red count is either one or two.

The [reader](../../../memory/facts.c) treats “some” as a lower bound of
one for a subgroup. A later or earlier positive exact count is compatible
with that bound; zero conflicts. A separate unknown clock or unapproved
price still has its own meaning.

For a total `n`, start each missing size at zero through `n`, each positive
unspecified size at one through `n`, and each known size at exactly its
reported value. If the groups cover everything and the overlap `b` is
given, each group has at least `b` members and the sizes sum to `n + b`.
If the overlap is unspecified, their sum must reach `n`. Bound the requested
group using the lowest and highest feasible values of the other. An empty
range signals conflicting reports. A single value establishes the answer.
Multiple feasible values call for a qualification. A positive intersection
and a correction withdrawing both original counts have ambiguous relative
scope; the reader declines that combination.

## What the finite check establishes

The [enumerator](../partial.c) assigns each of eight objects to neither
group, one group, or both. For each assignment it records the answers
consistent with the exact group sizes, then removes quantities or replaces
positive sizes with “some”. It also hides the intersection. It reads
these possible answers independently of the reader's interval calculation.

| Reports with a stated total from zero to eight | Reports | Trial 2 misses | Revised misses on each system |
|---|---:|---:|---:|
| Impossible | 9,531 | 1 | 0 |
| Exactly one possible red count | 1,118 | 6 | 0 |
| More than one possible red count | 241 | 0 | 0 |

These counts are per document order. Reversing the two documents gave
the same results. The tested language uses a specified total and two
exhaustive groups. It does not cover arbitrary English, additional
groups, or the authority of an outside source. The single-word unit is
copied literally, so a plural noun can remain plural with the number one.

The table uses questions asking for the total and red count together.
Asking only for the red count exposed a separate error: 780 of the 9,531
impossible reports received an unqualified answer. `make check` now asks
all three questions (both counts, red alone, total alone) for every report
in each order. All 65,340 checks passed on the M4 and the Moto G Power
5G (2023). An impossible report must disclose a conflict even when the
requested count is available.

The [correction test](../../../memory/test_facts.c) withdraws both old
counts and gives a new total and tall count for an exhaustive, disjoint
pair. The earlier reader recovered the red count on 1/45 inputs. The
current reader recovers it for all 45, in all six orders of the three
records on each device. These are native reader tests. We also checked
two examples through strict chat on both devices: the contradictory
three-hat report and the correction to eight hats including three tall
hats. The first disclosed the conflict and preserved the reported red
count. The second returned five red hats.

## Delivery on the M4 and Motorola

In the original limits trial the [16 strict streams](results.jsonl) matched the expected complete
answers and decisions on both systems, including both sides of all eight
pairs. Ten supplied counts, three reported conflicts, two qualified an
unknown subgroup and one declined a correction with an independently
reported positive intersection. The systems agreed on prompt IDs, natural
drafts through EOG, strict replies, source IDs and V3 bytes. Each stream
sent one text event. On cases 0, 1, 5 and 15 we also compared observed JSON,
release JSON and the release CLI. Those three paths matched the strict
stream and stored bytes on both systems. The [trace check](trace.py)
reconstructed all 40 observed prompts and drafts from 139 vocabulary pieces.
No new natural answers were graded.

| Median of 16 strict streams, ms | First parsed text | Complete | Transport residual |
|---|---:|---:|---:|
| M4 | 661.468729 | 661.500875 | 0.4007085 |
| Motorola | 1,550.8754375 | 1,550.8979165 | 2.9720255 |

The residual is completion minus native chat plus timed writes on the
same request. The measurements use new processes, including fresh retrieval,
and exclude startup, tickets and shutdown. Concurrent host tests can affect
timings. The 28 requests on the Motorola ran at thermal status 0. Cleanup
verified the hashes of all 113 staged files and 28 saved exchanges among
198 removed files, plus the owner marker. The original directory listing,
forwarding, services, power settings and governors matched afterward.

The revised standalone reader reproduced the two earlier panels in
optimized and sanitized host builds. The final release CLI matched all
232 earlier strict host results, including decisions, sources and saved
bytes. This is a host regression; the handset ran the 16 new cases.

| Record | SHA-256 |
|---|---|
| Protocol, source and build freeze | `2047957b7419d363ab0daf19b37e274a2a5bf03e1622997813850bb317a17501` |
| Input manifest | `2f23a7409f50ae2b110484f160582eecdec6cafd07679294ba29b988eaa0307f` |
| Records lock | `aa61aee5cce432f7be1e03d312e861c12bab569b7f18088c15e11f2b512fa578` |
| Host CLI freeze | `5d6af558f806ef4be3a3a3e7d790dbf9559afc5f846320e8b438fc316c96dbc9` |
| Host CLI records lock | `b49cebd31e21d78af028bf0b55626f666ab31335da59bcd3f1d51dc8a3af4667` |

## Reproduction

The native component checks use no checkpoint. Run from the checkout root:

```bash
set -eu
S=research/cog-to-cogs/coverage/limits
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-limits.XXXXXXXX")
cc -O2 -std=c11 -Wall -Wextra -Werror "$S/tests.c" research/memory/facts.c -o "$D/test_facts"
"$D/test_facts"
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
  OUT="$D" "$D/fact-tool"
MOLTAR_FACT_TOOL="$D/fact-tool" python3 -IB -m unittest discover -s "$S/../../verification"
MOLTAR_FACT_TOOL="$D/fact-tool" python3 -IB -m unittest discover -s "$S/.."
python3 -IB "$S/trace.py"
```

The historical [reader replay](replay.py) requires the reader in the
limits archive: it compares all 116 trial-1 decisions, including deferrals
on language the current reader now understands. For a current host run
with retrieval and generation, see [both scored panels](../REPRODUCE.md#current-host-with-both-models).

The secondary archive `build/cog-to-cogs/coverage-limits-evidence.zip`
has its own SHA-256 companion. Verify it before extracting. From the
`moltar-coverage-limits/` directory:

```bash
S=research/cog-to-cogs/coverage/limits
python3 -IB "$S/bundle.py" check
python3 -IB "$S/limits.py" check build/cog-to-cogs/coverage-limits
python3 -IB "$S/trace.py" raw
python3 -B "$S/cli.py"
```

The [host CLI replay](cli.py) compares the final release to the earlier
recorded strict HTTP output and saved bytes. To collect this supplement
in its own checkout, provide both original trial input and host trees,
the final freeze and no existing `build/cog-to-cogs/limits-cli` directory.
Pass the absolute path to the final lab as the only argument. It writes a
separate freeze and includes no new semantic judgments.

For new observations use an isolated checkout, the [trial 2 build
procedure](../REPRODUCE.md#new-measurements-on-an-isolated-checkout) with
the revised sources and a fresh lab in place of `next/`. Stop before
freezing. With `B` and `A` set to the new host and Android binary folders,
build the combined test under the name used by handset preflight. The
following assumes an arm64 Mac, NDK r27c, and the authorized handset
identified by `SERIAL` as the sole attached device.

```bash
S=research/cog-to-cogs/coverage/limits
R="$LAB/limits-run"
CC_A="$ANDROID_NDK/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android33-clang"
cc -O2 -Wall -Wextra -Werror "$S/tests.c" research/memory/facts.c -o "$B/test_facts"
"$CC_A" -O2 -Wall -Wextra -Werror -march=armv8.2-a+dotprod+fp16 \
  "$S/tests.c" research/memory/facts.c -o "$A/test_facts"
python3 -IB "$S/limits.py" freeze "$R" "$L"
python3 -IB "$S/limits.py" prepare "$R" "$L"
python3 -IB "$S/limits.py" host "$R" "$L"
python3 -IB "$S/limits.py" phone "$R" "$L" "$SERIAL"
python3 -IB "$S/limits.py" seal "$R"
```

The [protocol](PROTOCOL.md) uses the original transport, instrumentation,
ownership and cleanup checks. The test executable runs before host freeze
and on the phone after every staged file is verified. Its two tests must
both exit successfully before collecting any handset answer.
