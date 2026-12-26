# Moltar and determinism · TURBOCHARGER

[Conclusion and proposed interface](moltar_synth.md) · [Questions under test](moltar_reflect.md)

Four tests cover different boundaries. The first two reanalyse the frozen checkpoint experiment. The third calls Moltar’s native session code. The fourth runs a new, independent decision procedure on both machines. Only the last test compares complete output **bytes** across devices.

## 1. Does greedy decoding make an entire turn reproducible?

[Replay](moltar_replay.py) compared 100 questions in each of three modes: ordinary, shadow and filter. The original runs used no memory, greedy generation and a 64-token limit. The set comprises 60 controlled turns, 16 audit turns and 24 transfer turns. See the [original experiment](../research/colbert/experiment/README.md#measurements).

| Comparison | Equal |
|---|---:|
| Parsed HTTP bodies, M4 vs independent M4 repeat | 300/300 |
| Parsed HTTP bodies, M4 vs Moto G Power 5G (2023) | 297/300 |
| Shadow candidate reports across devices, including eight bypasses | 100/100 |
| Replayed action and selected ID across devices | 100/100 |
| Decisions reconstructed from shadow candidates vs actual filter behavior | 200/200 |

The only differing field was `response`. One audit question asked for the instructor at North Park’s bicycle repair workshop. The two machines expressed the same absence in different words in all three modes. The filter bypassed this non-quantity question. The recordings establish the difference; they do not isolate the operation that caused it.

**Strong alternative:** Standardize inference itself. [Thinking Machines’ batch-invariance experiment](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/#experiments) demonstrated repeatable greedy output in a controlled serving setup. That is a reason to take portable arithmetic seriously. Their result concerns a different engine. Moltar serializes chat operations, and no cause involving dynamic batching has been established here. Even identical logits could reproduce a wrong attribution.

### Does the same action imply the same context?

Recomputing the margin from stored features gave 25 differing MaxSim scores and 25 differing integer margins in 336 synthetic examples. The largest margin gap was 299 thousandths. All 336 single-passage actions agreed. The 24 reserve examples had zero differences on these measures.

For each of 48 synthetic questions, the replay enumerated every nonempty subset of the passages recorded for that exact question. It used archived scores, ascending row ID on a MaxSim tie, the top five, and the first maximum evidence margin. The 98,352 subsets reuse 336 observations. They are **offline combinations**, including incompatible edits, with no new encoding or generation.

| Cross-device difference | Subsets |
|---|---:|
| Ordered top-five list | 3,840 |
| Membership of that list | 640 |
| First result | 192 |
| Action or selected ID | 0 |
| Both deferred with different ordered lists | 1,032 |

On deferral the current prompt can see the changed list. This experiment cannot say how many replies would change. A separate constructed tie at `2,070` selects different IDs when the candidates are reversed. The replay also checks the two inclusive deferral boundaries and their immediate neighbors. An integer decision rule is reproducible given **ordered** input; a margin alone is insufficient.

## 2. Can we simply copy the number?

The offline control copies a signed integer only if the passage contains exactly one signed digit sequence. It has no access to expected answers. On `select`, the copy comes from the passage chosen by the replayed policy. “Keep fallback” uses the existing recorded answer on every other action. “Else `UNKNOWN`” suppresses generation on deferral too. Counts below are exact strings after trimming. Both devices’ records gave the same counts.

| Response policy | Challenge /60 | Transfer /24 | Transfer supported /12 | Transfer missing /12 |
|---|---:|---:|---:|---:|
| Recorded ordinary | 32 | 13 | 5 | 8 |
| Recorded filter | 50 | 15 | 3 | 12 |
| Copy first retrieved passage | 43 | 13 | 12 | 1 |
| Keep generation on selection, else `UNKNOWN` | 54 | 14 | 2 | 12 |
| Copy on selection, keep fallback | 55 | 19 | 8 | 11 |
| Copy on selection, else `UNKNOWN` | 59 | 18 | 7 | 11 |

Copying recovered all six negative map temperatures. It also assigned the marina office’s **55** permits to the ferry office and a thermometer reading **beside** the cabinet to the **inside**. On the latter example the actual filter selected the wrong passage, but generation correctly refused. Forcing the number removed that protection. This rules out using a high margin and a unique integer as sufficient authority.

These are retrospective controls on already inspected examples. The transfer set was new to the frozen scorer, and has since been used for diagnosis. Under the original factual review, which allows extra correct units and rejects contradictory answers, ordinary and filtered transfer replies both scored 15/24. The table measures exact formatting and content together.

## 3. Do equal recall IDs mean equal memory?

The [C probe](moltar_recall.c) inserted the archived instructor question and one of the two observed responses into each of two fresh M4 sessions. It then added the same unrelated engine exchange, saved, destroyed and reloaded each session, and asked the native ranker “Who teaches the bicycle repair workshop at North Park?”

| Source of recorded reply | Saved bytes | Only recalled ID | Recalled answer bytes |
|---|---:|---:|---:|
| M4 | 514 | 0 | 53 |
| Moto | 554 | 0 | 93 |

The ARM64 and sanitized scalar builds agreed. The user-only term index selects the same exchange. The text available to the next prompt differs after a restart. No next-turn answer was generated in this probe. A replay record needs the actual history revision or bytes as well as the IDs.

## 4. Can a narrower decision be invariant to ordering?

The [standalone resolver](moltar_resolve.go) takes an explicit request, a pinned snapshot digest and typed source records. Each source record is itself the evidence. This test supplies both the interpretation and the facts; it performs no text extraction. Go was used to run one small reference implementation on macOS and Android without changing Moltar’s build.

**Counterexample to top-five completeness.** Two six-record sets have the same first five records. In one, record 7 agrees with record 2 at −4 °C. In the other it reports −3 °C. The required decisions are `ANSWER -4 2,7` and `CONFLICT - 2,7`. Any procedure seeing only the five shared records and the count must give the same answer in both cases. Returning five under the second set’s pinned digest produced `ERROR`. The fixture constructs this prefix directly; it does not claim the live neural ranker produced that ordering.

**Refinement.** Remove neural scores, passage order and dialogue from the final rule. Check the entire pinned set, resolve explicit replacements, group live records by value and sort the supporting IDs. A first or last writer rule fails on independent disagreements. A conflicting fork must remain visible.

The [test generator and independent checker](moltar_trials.py) covered:

- 24 ways for four consecutive records to reference an earlier record or start a new report, crossed with 16 assignments of `−7` or `0` and all 24 physical orders. That is 384 distinct states and 9,216 orderings.
- 57 targeted cases, including the cabinet, offices, duration vs temperature, ambiguous requests, correction chains, conflicts, repeated reads of a prior snapshot, missing or altered rows, additional unapproved rows, bad units, numeric boundaries and malformed references. A disagreement at the end of 10, 100, 1,000 or 4,096 rows remained visible. A 4,097-row input returned `ERROR`.

**Observed:** Two separate processes per platform returned the expected 9,273 lines each. All four streams were identical, including every citation: 3,611 `ANSWER`, 5,623 `CONFLICT`, 4 `UNKNOWN`, 2 `CLARIFY` and 33 `ERROR`. These counts describe deliberately constructed tests. They measure no real-world accuracy rate. A reversed sequence of independent requests on the host returned the reversed output. The checker rejected a changed answer, a truncated file and an extra line.

| Stream | Bytes | SHA-256 |
|---|---:|---|
| Input | 2,736,693 | `de713158f6da46e49fc20b1946b662f65ca373bae5e5b506fef383aab09f5728` |
| Each output | 1,090,063 | `ad6c32fc2f18631bcfd1def806dd37a29fdd84bf02b7f8f974f8cbd90b2f6849` |

Hardware: Apple M4 and Moto G Power 5G (2023), both ARM64. Android 14, shell UID 2000, `taskset c0`, `sugov_ext` before and after. The temporary probe was removed. The checks did not exercise a native production integration, source admission, crash recovery of a fact store or automatic interpretation of English.

## Reproduce

Run from the repository root or extracted evidence directory. Tests used Python 3.9.6, Go 1.27.3 and Apple Clang 21. Only the archived replay needs `moltar-evidence-eb11543.zip`; its expected SHA-256 is pinned in the script. There are no checkpoint or package downloads.

```sh
work=$(mktemp -d)
python3 -B -S journal/moltar_trials.py > "$work/input"
CGO_ENABLED=0 go build -trimpath -o "$work/resolve" journal/moltar_resolve.go
"$work/resolve" < "$work/input" > "$work/host-1"
"$work/resolve" < "$work/input" > "$work/host-2"
python3 -B -S journal/moltar_trials.py --check "$work/host-1" "$work/host-2"

# Use distance_ref.c in place of distance.S for the portable scalar kernel.
cc -O2 -Wall -Wextra -Werror -Iresearch/memory journal/moltar_recall.c \
  research/memory/session.c research/memory/recall.c research/lcvdb/init_ref.c \
  research/lcvdb/build_ref.c research/lcvdb/search_ref.c research/lcvdb/distance.S \
  -lm -o "$work/recall"
python3 -B -S journal/moltar_replay.py moltar-evidence-eb11543.zip --recall-probe "$work/recall"
```

For a connected ARM64 Moto with the same CPU mask, using `adb` from the Android platform tools:

```sh
GOOS=android GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -o "$work/phone" journal/moltar_resolve.go
(
  set -eu
  dir=$(adb shell mktemp -d /data/local/tmp/moltar-resolve.XXXXXXXX)
  case "$dir" in /data/local/tmp/moltar-resolve.????????) ;; *) exit 1 ;; esac
  cleanup() {
    adb shell rm -f "$dir/probe"
    adb shell rmdir "$dir"
  }
  trap cleanup EXIT
  adb push "$work/phone" "$dir/probe"
  adb shell chmod 700 "$dir/probe"
  adb shell -T taskset c0 "$dir/probe" < "$work/input" > "$work/phone-1"
  adb shell -T taskset c0 "$dir/probe" < "$work/input" > "$work/phone-2"
  python3 -B -S journal/moltar_trials.py --check "$work/host-1" "$work/host-2" \
    "$work/phone-1" "$work/phone-2"
)
```

[Synthesis →](moltar_synth.md)
