# Semantic Memory: does the conclusion still apply?

**An inspection can still have passed even when we can no longer rely
on its clearance.** On the Motorola and M4 the reader preserved the
inspection result, withheld current clearance after an earthquake, and
waited for a new inspection. It followed a policy we supplied in a
controlled register. It has no way to assess a real bridge.

The standalone reader made **1,784 reviews of saved conclusions** per
build. All 1,784 matched the expected decision and a fresh answer from
the updated records, including the source revision and citations. The
hardest outstanding problem is still reading unstructured evidence.
The experiment stays separate from chat, sessions, retrieval and LFM2.

[Protocol](PLAN.md) · [Try it and reproduce](REPRODUCE.md) ·
[Examples](examples.jsonl) · [Counts, times and checksums](results.json)

## RAW — watch one conclusion change

We asked two questions about Oak0, saved both answers, then restarted
the process between revisions. The policy says a passing inspection
grants clearance, a failed inspection denies it and a local earthquake
requires a new inspection. Repainting has no bearing on clearance.

| Update | Did the last inspection pass? | Is there current clearance? |
|---|---|---|
| Oak0 passes inspection | Yes | Yes |
| An earthquake at Pine0 | Yes | Yes |
| Oak0 repainted | Yes | Yes |
| An earthquake at Oak0 | Yes | Requires reinspection |
| Oak0 passes a new inspection | Yes, new evidence | Yes, new evidence |
| Oak0 fails its next inspection | No | No |

For the fourth row, the reader cited revision 1 for the inspection
and revision 4 as the reason it withheld clearance. No record said
the bridge was damaged. The two questions shared an initial answer
and diverged under a single update.

We ran this sequence on 50 named sites, reversing the outcomes of the
last two inspections at half of them. A separate test tried every
three-event continuation of an initial pass using pass, fail, earthquake
and repainting: 64 histories, 384 reviews. Repeated questions and
substitutions of names are controlled tests of the rules.

## NODES — what the five checks do

| Question | Representation and decision |
|---|---|
| **Scope:** which situation? | Each update has a notebook, revision, type and named sections. An implicit game needs a unique game. A new game can make an old question ambiguous. |
| **Identity:** which mentions refer to the same play? | A repeated play ID or “Same play” links to an earlier row. “Next play” introduces a separate event even with identical words and yardage. |
| **Validity:** does it count? | Keep the initial statement and the ruling separately. Exclude misses and void kicks. Keep unresolved rulings open. |
| **Completeness:** is this evidence sufficient for this question? | A partial record can establish a lower bound. An exact game result requires explicit closure and a stable result with stable citations. |
| **Conclusion relevance:** does the previous answer still apply? | Store the question, scope, operation, threshold, value, evidence section, selected rows and revision through which it was checked. Review subsequent updates against those dependencies. |

The [reader](evidence.c) stores immutable source text, typed clauses,
byte offsets and links. A new named game report replaces that game's
reading. Bridge observations form a sequence in arrival order. In
either domain, an unreadable named update blocks stale answers for that
subject. An update whose scope cannot be recognized blocks earlier
conclusions that might depend on it.

The [decision procedure](reason.c) examines the changes since a
conclusion was saved. The stored question and operation determine
which changes matter. It can retain the original proof when its
premises are unaffected. Otherwise it calculates again. A separate
[verifier](verify.c) traverses the history forward and checks each
proposed approval before the first output frame. Reuse also goes
through verification. The independent code paths share the same
interpretation of the source.

`review` compares the current evidence with the **original saved
claim** every time. It returns the old basis separately and leaves
the journal unchanged. A renewed or changed answer becomes a new
reference point only if explicitly saved under a new key.

### How much of the game is missing?

At halftime a log listed successful kicks of 20, 40 and 31 yards.
The next revision said “Final.” and still listed only those three.
The last revision explicitly covered every attempt and included a
50-yard score.

| Question | Halftime | Final, coverage unspecified | Final, exhaustive |
|---|---|---|---|
| Were any made? | Yes | Yes | Yes |
| Were at least three made? | Yes | Yes | Yes |
| Were at least four made? | Unknown | Unknown | Yes |
| Were at least five made? | Unknown | Unknown | No |
| How many were made? | Unknown | Unknown | 4 |
| Longest? | Unknown | Unknown | 50 yards |

“Final” establishes that play ended. The reporting can still omit a
score. A partial record gives no denominator for a completeness
percentage. Settled positives count under the current evidence; a
later correction can still revise them. Across 50 such sequences, 900
answers were supported and 900 questions correctly withheld.

Even an exhaustive list can leave an outcome unresolved. We generated
every sequence of zero through three attempts drawn from made, void,
under review and missed, at fixed distances 40, 21, 40. We tried
each sequence under three coverage conditions and asked 11 questions.
The [reference calculation](oracle.py) enumerates every resolution of
each pending kick. The native code proposes an answer using the two
extreme cases and verifies supported numerical answers across every
subset. Threshold answers use definite witnesses or an upper bound.

Of the 45 exhaustive logs with a pending ruling, **157 of 495 questions
were answerable**. In 338 the unresolved event mattered. In 22 of
those 338 the number stayed the same while its evidence changed.
For example, if a second 40-yard score is under review, 40 can remain
the longest distance. The set of tied winners still depends on the
ruling. Our scoring rule requires every winner's citation.

## REFLECT — where the checks helped and where they failed

### Saved conclusions

| Review result | Meaning relative to original claim | Reviews |
|---|---|---:|
| Retained | Original proof still applies | 427 |
| Renewed | Same answer, new supporting revision | 475 |
| Changed | Different answer established | 325 |
| Suspended | Current evidence insufficient | 557 |
| Total | 500 site reviews, 384 sequence reviews, 900 game reviews | 1,784 |

The 557 suspensions came from scope ambiguity (300), local earthquakes
(107), unreadable replacements (100) and loss of complete coverage (50).
All 1,227 answerable reviews were supported. Always returning the saved
value would match 902 current answers. Only 427 would retain the right
proof. Dropping every conclusion at the first update would lose 1,227
answerable requests. These two comparisons are counts from the same
reference histories. We ran the actual fresh-query comparison on both
devices, alternating request order within phases.

### Controlled questions

| Primary contrast | Supported / 100 | Both sides / 50 |
|---|---:|---:|
| Change only the named game in the question | 100 | 50 |
| Change the repeated play ID | 100 | 50 |
| “Same play” versus “Next play” | 100 | 50 |
| “The kick counted.” versus “The kick is void.” | 100 | 50 |

The last three reuse the [earlier identity texts](../identity/README.md)
inside an explicit complete game log. The earlier linked reader passed
the ID pairs and failed all the same/next and ruling pairs. The new
grammar handles those particular phrases. All seven operations on each
side passed with the exact primary rows. Unqualified questions on
two-game logs asked for a game in all 350 cases. Fifty requests for an
absent game deferred.

Across all controlled phases, including direct repeats, there were
**7,153 supported answers and 4,598 correct deferrals** per build.
All annotated source rows, links, saved proofs, decisions, sentences
and reasons matched. There were zero unsupported approvals and zero
lost answerable requests in these controls.

### Human-written evidence

The `game` interface imports the previous linked reader's interpretation.
Its caller asserts one complete game. The `record` interface requires
explicit sections and coverage in a controlled language. We measured
the effect of each assumption on the same 28 DROP articles.

| Replay | Result per build |
|---|---|
| Four earlier historical panels through `game` | 400/400 supported; 200/200 pairs |
| Third historical study through `game` | 176/200 supported; 88/100 pairs; 24 deferrals |
| 26 single-game articles through `game`, seven operations | 63/182 supported; 119 deferrals |
| Same 26 articles through `record` | 0/182 supported; 182 deferrals |
| Two multi-game articles through `game` | 7 unsupported approvals on `nfl_566`; 7 correct deferrals on `nfl_1399` |
| Same two articles through `record` | 14 deferrals |

The historical interface preserved every previously supported answer.
Each third-study panel still scored 88/100 and 44/50 pairs. On
`nfl_566` it still combined a regular-season finale and a playoff game
into five kicks totaling 168 yards. The seven operations include count.
The machine ledger also repeats count as a separate primary question,
giving eight unsupported responses on that one passage.

The strict reader rejected all 28 unmarked articles as unreadable. That
withheld 63 previously supported answers across the seven operations.
The two multi-game refusals show no ability to discover the game
boundary. Declining every unfamiliar format is insufficient. These
are historical replays with the original [source judgments](../identity/REVIEW.md),
including the [disputed historical kick](../THIRD.md).

## SYNTHESIZE — what the phone spent

Medians in microseconds on 1,784 paired requests per path. The clock
starts at a ready process. The first frame contains the whole sentence;
the second contains the decision, evidence and timing fields.

| Measurement | Motorola review | Motorola fresh | M4 review | M4 fresh |
|---|---:|---:|---:|---:|
| Interpret question | 4.384 | 3.770 | 0 | 0 |
| Check changes / reason | 10.077 | 6.769 | 1 | 0 |
| Verification interval, including deferrals | 10.461 | 11.346 | 0 | 0 |
| Native request to ready text | 48.923 | 40.000 | 2 | 1 |
| First text at client | 2,690.584 | 2,677.9795 | 7.583 | 6.875 |
| Completion at client | 2,700.7295 | 2,685.7715 | 12.042 | 10.542 |
| Completion p95 | 3,046.875 | 3,036.833 | 27.417 | 26.208 |
| Client residual | 2,650.341 | 2,643.176 | 9.916 | 9.167 |
| Peak query process bytes | 5,406,720 | 5,406,720 | 2,506,752 | 2,506,752 |

The within-pair median cost of review was **9 µs native and 18.042 µs
through ADB**. Those are medians of paired differences. The columns
are independent medians. On the 1,227 supported reviews alone, native
time was 52.308 µs and completion was 2.698750 ms. The residual includes
framing, pipes, ADB, scheduling and client parsing. Verification runs
only for proposed approvals. Zero intervals, particularly on the M4,
reflect timer resolution. The host and handset collections launched
alongside the sanitizer collection; this is one visit with a shared
client, without an isolated estimate of contention.

| Publication path | Writes | Motorola prepare / save µs | M4 prepare / save µs |
|---|---:|---:|---:|
| `record`, including the 28 unmarked articles | 1,689 | 8.692 / 1,250.770 | 0 / 208 |
| `game`, historical reports | 628 | 481.0775 / 1,849.308 | 52.5 / 306.5 |
| `remember`, decide and store proof | 378 | 11 / 1,112.269 | 0 / 170 |

These paths receive different inputs. Publication rewrites the snapshot.
Across 72 process starts the median time to ready was 160.1132085 ms
on Motorola and 3.051813 ms on M4, including empty starts. Reloading the
500-entry journal of 105,112 bytes took 2.258769 ms and 0.391 ms
respectively in the final update phase. Peak process bytes across all
paths were 6,451,200 and 2,539,520.

Each build completed 36 phases, 2,695 writes, 364 rejected writes and
16,999 queries. All snapshots reconstructed byte for byte. ASan/UBSan
and the release binaries agreed. All 36 handset checks showed thermal
status zero. Cleanup removed 29 files plus the marker. The checked
device identity, directory listing, services, settings, governors and
forward list matched the original state.

**Decision:** keep the experiment isolated. The reader can distinguish
an incomplete record from an outdated conclusion when the source
provides the necessary structure. The next unresolved measurement is
whether it can establish those premises from ordinary evidence without
trusting a false scope declaration or losing supported answers. The
full reliability gate remains open. The same AI designed the rules
and reviewed the fixtures. External replication and independent human
judgment remain outstanding.

Method: [Lincoln Manifold Method](https://github.com/anjaustin/lmm/tree/55719c0a2308d1a3f29ca656ed7b6287be33bca2).
Historical source: [DROP, Dua et al., NAACL 2019](https://aclanthology.org/N19-1246/).
Adapted examples and annotations use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
