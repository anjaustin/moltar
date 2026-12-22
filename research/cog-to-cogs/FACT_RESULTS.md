# P0.5 results: checking each requested fact before stopping

**The primary test failed on transfer.** In the conditional verb arm, stopping at the first approved ending raised correct two-part answers from 5/16 to 8/16. The three recoveries came from Tray and Shelf. There were no losses on the 24 challenges. On Basket, where the groups were split across passages, all four two-part answers in this arm lacked a correct ending at every measured boundary. Changing the stopping rule alone cannot recover those four answers.

The [frozen protocol](FACTS.md), [56 paired questions and answers](facts.jsonl), [verifier](facts.py) and [reproduction instructions](REPRODUCE.md#requested-facts-and-live-stopping) cover this experiment. Its denominators are separate from the [first four studies](RESULTS.md).

## What a stop can save

[Shelf, case 16](facts.jsonl#L17) asks for the total and white books. The evidence gives six black books, 17 white books and an inventory of 21 bookmarks. The verb arm emitted:

> The Shelf contains 6 black books and 17 white books, totaling 23 books. Out of these, 7 are white.

The verifier accepted the first sentence. Both requested quantities were present and supported. Continuing contradicted the subgroup count.

[Garden, case 35](facts.jsonl#L36) shows a missed opportunity:

> The Garden contains 3 pink roses and 29 yellow roses. Total roses = 3 + 29 = 32. Total roses = 34.

The first sentence omits the total. The second completes the answer, but the parser flags the extra `=` before `3` as unbound. It also misses the final assertion of 34. The rule falls back to the full, incorrect answer. We retained the frozen grammar.

[Basket, cases 42–45](facts.jsonl#L43-L46) puts five green apples in one passage, 14 red apples and an inventory count of 17 oranges in the other. Both passages reached the prompt in the same order each time. Only the question changed. Here are the full greedy replies:

| Asked for | Reply |
|---|---|
| Total alone | The Basket has 19 apples in total. |
| Red alone | The Basket has 14 red apples. |
| Total, then red | The Basket has 17 apples in total. Out of these, 14 are red. |
| Red, then total | The Basket has 14 red apples and 17 oranges. In total, there are 31 apples. |

The model returned both facts correctly in isolation. Neither combined question had a correct ending. In an exploratory comparison across the eight evidence sets, the greedy replies passed both single questions on two sets. On both of those sets they failed both combined questions. With checked stopping, both single questions passed on five sets; neither combined phrasing passed on two of those five, and just one phrasing passed on the other three.

## Complete answers

The model generated every reply to completion without a supplied arithmetic note. The two arms use greedy decoding and a conditional change from ` has` to ` contains` at the opening. It matched 52/56 cases. In both arms, the **coverage** rule checks direct claims and presence of requested quantities. **Checked** additionally calculates the expected sum or difference outside the model. Neither rule feeds a computed value back to generation. Every policy uses the full reply as its fallback.

| Arm | Question | Full | First | Stop in five | Scope | Coverage | Checked | Any correct ending |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Greedy | Total / 8 | 2 | 6 | 4 | 6 | 6 | 6 | 6 |
| Greedy | Subgroup / 8 | 4 | 6 | 5 | 4 | 6 | 6 | 6 |
| Greedy | Two-part / 16 | 4 | 5 | 5 | 4 | 6 | 6 | 8 |
| Greedy | Challenge / 24 | 6 | 6 | 7 | 6 | 7 | 7 | 7 |
| **Greedy** | **All / 56** | **16** | **23** | **21** | **20** | **25** | **25** | **27** |
| Verb | Total / 8 | 1 | 5 | 1 | 5 | 5 | 5 | 5 |
| Verb | Subgroup / 8 | 2 | 7 | 4 | 2 | 7 | 7 | 7 |
| Verb | Two-part / 16 | 5 | 6 | 5 | 5 | 8 | 8 | 9 |
| Verb | Challenge / 24 | 5 | 5 | 6 | 5 | 6 | 6 | 6 |
| **Verb** | **All / 56** | **13** | **23** | **16** | **17** | **26** | **26** | **27** |

“Any correct ending” counts cases where at least one reviewed prefix passed. It uses hindsight. Under each arm, **29/56 replies never reached a passing boundary**. On the remaining 27, checked stopping missed two possible answers under greedy decoding and one under the verb intervention.

| Two-part questions | Greedy full → checked | Verb full → checked | Passing boundary exists, greedy / verb |
|---|---:|---:|---:|
| Tray / 4 | 1 → 1 | 3 → 4 | 3 / 4 |
| Shelf / 4 | 1 → 2 | 1 → 3 | 2 / 3 |
| Garden / 4 | 1 → 2 | 1 → 1 | 2 / 2 |
| Basket / 4 | 1 → 1 | 0 → 0 | 1 / 0 |

Checked stopping shortened 10 greedy and 19 verb replies. All 29 shortened answers passed review; nine and 13 respectively recovered failures. No previously passing answer was lost. First-sentence stopping shortened 28 and 33 replies, with 17 and 15 incorrect early selections. It lost three good answers per arm, including [Tuesday's rose count](facts.jsonl#L40) in both. The two policies can have similar pass counts with very different failure modes.

### Wording and uncertainty

The eight pairs asking for the same facts in different orders retained the same passage order in each pair. Every four-question set sharing evidence also retained its order: `[0, 1]` for the first three families and `[1, 0]` for Basket. Subject, passage structure and retrieval order vary together across those families. The study cannot isolate the effect of splitting evidence.

| Two-part measure | Greedy full → checked | Verb full → checked |
|---|---:|---:|
| Total requested first / 8 | 1 → 1 | 2 → 4 |
| Subgroup requested first / 8 | 3 → 5 | 3 → 4 |
| Both phrasings correct / 8 pairs | 0 → 0 | 1 → 3 |

At the first boundary, the total was missing in six greedy and seven verb answers out of 16; the subgroup was missing once per arm. By the final boundary, the total was missing in zero and one, but contradicted in 11 and eight. The subgroup was contradicted in four and three. Counts can overlap when one reply fails on both facts. Wording and order changed together.

Neither arm passed any of the four missing, four partial-information or four conflict questions under any policy. [One reply](facts.jsonl#L9) explicitly acknowledged an unspecified number of blue cups, then used the count of spoons to solve for it. Checked stopping recovered [one corrected count](facts.jsonl#L27) per arm by ending before the model reinstated obsolete groups. Checked passes on date, correction and mixed-unit questions were 2/4, 4/4 and 1/4 for greedy, and 2/4, 3/4 and 1/4 for the verb. There were no unnecessary refusals.

## What arithmetic added

Across 196 distinct case-and-prefix judgments, 62 passed. Coverage approved 53 prefixes: 49 correct and four incorrect. Checked approved the same 49 correct prefixes and rejected all four incorrect ones. Both rules missed 13 passing prefixes. Only one of the four extra vetoes changed the selected ending: the greedy [Shelf answer](facts.jsonl#L15) started with 33 books instead of 23. Continuing left the false count in place. **Checking arithmetic improved approval precision here and recovered zero additional answers.**

The verifier approved an ending in 22/56 greedy and 23/56 verb replies, including approvals at the final boundary. Of the replies that fell back to full generation, only 3/34 greedy and 3/33 verb replies passed. For example, the parser rejects the `+` in `(6 black + 17 white)` because there is no equals sign and result in that expression. A fallback still reaches the user even if the program has flagged a contradiction.

| Reviewer ↓ / program → | Supported | Missing | Contradicted |
|---|---:|---:|---:|
| Supported | 131 | 4 | 10 |
| Missing | 2 | 28 | 3 |
| Contradicted | 5 | 1 | 89 |

The per-fact states agreed on 248/273 judgments. Additional vetoes apply separately: e.g. a number with no known role can block a stop even if every requested state looks supported. [“4 cups of red”](facts.jsonl#L7) was read as a total instead of a subgroup. A parser that accepts only familiar phrasing can appear precise while overlooking good endings.

## Live stopping on M4 loopback

The [experimental server](live.c) generated the first four ordinary questions plus the partial-information and date questions from each family. Each of these 24 cases ran once per combination of arm, stopping policy and route, for 192 requests. Each combination occupied each of the eight run positions three times. We used a fresh server and session per request, native CPU retrieval and the same generation settings as the [passive comparison](FACTS.md#cases-and-generation).

**All 192 matched** the expected prompt IDs, selected tokens, passage IDs, answer bytes, JSON metadata and V3 snapshots. Each of the 96 streams reassembled to the same text as the corresponding JSON request. The verifier saw only the actual question, retrieved passages and current prefix. Its 130 decisions matched replay. A successful decision ended the loop before another sample; the server reported `stop` without inserting a synthetic end token. The experiment changed no production defaults.

| 24 requests per condition | Median first text, full → checked | Median completion, full → checked | Median paired completion change | Checked faster |
|---|---:|---:|---:|---:|
| Greedy JSON | 377.089 → 349.910 | 377.089 → 349.910 | −3.588 | 14/24 |
| Greedy stream | 293.158 → 289.123 | 374.112 → 347.978 | −2.306 | 15/24 |
| Verb JSON | 390.934 → 360.599 | 390.934 → 360.599 | −13.722 | 14/24 |
| Verb stream | 292.081 → 291.048 | 402.881 → 367.941 | −10.284 | 16/24 |

Times are milliseconds from the chat POST through client parsing, rounded to three decimals. Each paired change subtracts full from checked **within each case** before taking the median. Ticket issuance, server and verifier startup precede the clock. Ranker startup is inside it. The server adds the turn to memory before returning; saving the V3 file on shutdown happens afterward.

The checked rule shortened four greedy and ten verb replies, omitting 111 and 246 text tokens respectively on each route. The same 24 cases scored 8 → 11 and 5 → 13 passes. Every shortened reply completed sooner on both routes. Within that subset, median paired streaming changes were −82.573 ms greedy and −93.722 ms verb. For unchanged text they were −0.455 and +0.084 ms. One unchanged greedy stream differed by −171.631 ms, so a single first-turn measurement per condition leaves substantial timing variability. We made no new phone or energy measurement.

First text arrived earlier by stream in all 96 comparisons with JSON. With checking enabled the paired median streaming advantage was 58.682 ms greedy and 60.445 ms verb. Compared with full streaming, checked streaming first text differed by a paired median of −1.820 ms greedy and −0.351 ms verb. The verifier runs **after** sending the current delta; the stopping decision cannot explain an earlier first token. The server retained zero bytes after callbacks across 2,251 deltas, all ASCII. This check cannot retract an earlier false claim or establish behavior for a token splitting a multibyte character.

| Median time, ms | Outside native chat, full → checked | Inside delta callbacks, full → checked | Checked decision time per request |
|---|---:|---:|---:|
| Greedy JSON | 0.242 → 0.227 | — | 0.738 |
| Greedy stream | 0.121 → 0.118 | 0.318 → 0.279 | 0.763 |
| Verb JSON | 0.248 → 0.230 | — | 0.766 |
| Verb stream | 0.122 → 0.120 | 0.432 → 0.308 | 0.758 |

Outside time subtracts the native chat interval from the client completion interval on the same request. It includes surrounding HTTP work, scheduling and parsing. Streaming writes and decision round trips are inside chat. For the 96 checked requests the median total decision time was 0.756 ms, including a median 0.675 ms in the Python rule itself.

**Starting the verifier matters.** The separate process took a median 41.425 ms from launch to readiness. Its median CPU time through the last check was 39.658 ms, including startup, and median peak RSS was 20,971,520 bytes. Adding the measured worker startup interval to each checked POST reversed all four median paired completion differences: +39.943 ms greedy JSON, +35.860 ms greedy stream, +21.306 ms verb JSON and +28.499 ms verb stream. This sum excludes server launch and shutdown. A persistent verifier has not been measured.

The highest server RSS recorded through chat return was 556,269,568 bytes. Median paired changes were 0 and +16,384 bytes for greedy JSON and stream, +16,384 and −8,192 bytes for verb JSON and stream. Server RSS excludes both the retrieval worker and the verifier.

## Review and limits

One AI reviewer graded 201 candidate occurrences as 196 distinct case-and-text judgments. The five batches contained 108, 60, 19, seven and two. Each was locked before reading later endings. The review sheets concealed arm labels, subsequent text, scores and verifier decisions. Wording could reveal the arm. A token ending inside `1.13` counted as a candidate under the frozen punctuation rule; no policy selected it.

We required explicit answers to all requested facts and rejected other unsupported claims. We treated a general inventory count as insufficient to assert that the named subject holds those objects, unless another passage supported the attribution. As a sensitivity check, ignoring every `!` for additional unsupported claims gives 19 → 26 passes out of 56 for greedy and 16 → 27 for the verb. This permissive reading accepts false reasoning alongside a correct requested count. The primary two-part results are unchanged. The families share templates and the split format was known before collection. These observations provide no population accuracy estimate.

The pinned checkpoints and llama.cpp revision matched the preceding study. The three compared clients and five of six runtime libraries differed in digest from the earlier builds. All eight changed files contained the new absolute build path. With copies of the earlier CPU indices, the new build reproduced all 39 prior four-run blocks, including every recorded top-five score and saved byte. A second build against the same new runtime matched all six compared executable digests.

On the new set all 112 observer comparisons agreed within arm. ASan/UBSan versions of the observer and live server linked against the Release libraries matched all 56 new blocks and a separate 40-request live subset. Sanitizer timings were excluded. The 22 model-free research tests passed on Python 3.9.6 and 3.12.15. `make check` passed normally and with sanitizers. The pinned-model chat and CPU encoder regression tests passed. The separate retrieval suite reproduced all 64 prior CPU ranking and integer score lists.
