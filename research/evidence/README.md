# Moltar Evidence

Score passages for short English questions about temperature, price, duration, mass, distance or counts. The caller supplies the candidates and retains the original text and source IDs.

**A high margin does not establish a fact.** On 30 deliberately misleading questions with missing evidence, each v1 profile selected a passage 24 times. Both also selected one side of all 12 conflicting pairs. Use the raw score for inspection. If false selections are costly and the original text is available, see [guarded decisions](#guarded-decisions) and the [caller review example](#caller-review-example).

This C11 library has no checkpoint loader, network client, database, persistent state or heap allocation of its own. It uses standard C and math functions. You can copy this directory and the Moltar license into a separate project. The public [header](moltar_evidence.h) supports C and C++.

## Try it without a model

From this directory:

```sh
make
make test
build/host/moltar-evidence --lexical 'How much is the pass?' \
    'The pass is valid on Friday.' 'The pass costs 12 dollars.'
```

```json
{"profile":"lexical-v1","margins":[-6783,6089],"decision":"select","selected":1}
```

Index `1` is the second passage. The CLI accepts 1–5 candidate strings in the order supplied. Use `--guarded` in place of `--lexical` to apply an additional text check, or `--aligned` with exactly 18 space-separated numbers for one precomputed vector. Invalid input returns a nonzero exit status. The CLI links the scorer statically and runs with the platform system libraries alone.

`make` builds `libmoltar_evidence.a`, a shared library (`.dylib` or `.so`) and the CLI under `build/host/`. Use `make static`, `make shared` or `make cli` for a single artifact. Override `OUT` for an isolated build. For Android arm64 with NDK r27c, run `make TARGET=android ANDROID_NDK=/path/to/android-ndk-r27c`. Outputs go to `build/android/`; the default API level is 33.

Build from this checkout for the current subject and unit checks. The prebuilt files in `reports/Moltar Evidence.zip` preserve the earlier release used for the [original verification](../colbert/experiment/REDTEAM.md).

## Choose the inputs

| Available data | Entry point | Requirement |
|---|---|---|
| Question and passage text | `mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL, …)` | Separate ten-feature model; no encoder |
| Text and per-token best matches | `mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &alignment, …)` | Compatible token alignments from the pinned encoder |
| A precomputed feature vector | `mev_score(profile, values, count, &margin)` | All 10 or 18 values in the specified order |
| Another extraction implementation | `mev_evaluate(profile, callback, context, …)` | Provider must reproduce the chosen feature definitions |

`MEV_ALIGNED_V1` uses the original 18 doubles plus bias (152 parameter bytes on the tested targets). `MEV_LEXICAL_V1` has ten separately fitted weights plus bias (88 bytes). Both profiles ship in the library. Supplying zeros in place of missing alignment data is invalid. A new encoder or different feature definitions require validation and potentially refitting.

## Embed in an application

Build [this text example](examples/lexical.c) with `cc -std=c11 -I. examples/lexical.c build/host/libmoltar_evidence.a -lm -o example`. See also [the numerical client](examples/precomputed.c) and [the alignment adapter](examples/alignment.c).

```c
#include "moltar_evidence.h"
#include <stdio.h>

int main(void) {
    const char *question = "How much is the pass?";
    const char *passages[] = {"The pass is valid on Friday.", "The pass costs 12 dollars."};
    int32_t margins[2];
    for (size_t i = 0; i < 2; ++i) {
        int rc = mev_evaluate(MEV_LEXICAL_V1, mev_lexical, NULL,
                              question, passages[i], &margins[i]);
        if (rc == MEV_BYPASS) { puts("Unsupported question"); return 0; }
        if (rc != MEV_OK) return 1;
    }
    size_t selected;
    switch (mev_decide(MEV_LEXICAL_V1, margins, 2, &selected)) {
        case MEV_SELECT:  puts(passages[selected]); break;
        case MEV_DEFER:   puts("Review the candidates"); break;
        case MEV_ABSTAIN: puts("No strong match"); break;
        default: return 1;
    }
    return 0;
}
```

Use NUL-terminated UTF-8 strings. The text entry points reject malformed UTF-8 and inputs consisting only of bytes at or below ASCII space. Validate lengths and termination in the calling application. Use short passages like the original index chunks (at most 1,600 bytes). The built-in parser uses ASCII words and a short list of units, symbols and time markers. Feature extraction ignores instructions after `?` and bypasses inputs with multiple question marks. The optional guard also checks trailing unit requests. A provider is synchronous; its context and strings need only live until the call returns. Use separate mutable contexts and output buffers for concurrent callers.

### Provider contract

A callback receives `(question, passage, context, double *out)`. Write at most 18 doubles. Return the **number written** (10 or 18), `MEV_BYPASS` for an unsupported question, or `MEV_ERROR` for a failed extraction. `mev_evaluate` validates the reported dimension and feature ranges. Only `MEV_OK` writes a margin. The [test](test_evidence.c) demonstrates an independent cached-vector provider and failures such as a missing value. Raw vectors and custom callbacks are trusted for provenance; range checks cannot establish where the numbers came from.

For `mev_aligned`, pass a `mev_alignment` containing the actual encoder fingerprint and 1–32 `mev_match` entries in question-token order. Each entry contains the best cosine and its zero-based document row (0–511, earliest row on ties). Exclude the query tag, padding and trailing instructions. The fingerprint must match `mev_encoder_id()`. Moltar obtains it from the loaded LFM2-ColBERT-350M-Q4_0 checkpoint and verifies the index separately. A single similarity score or a sentence embedding cannot replace these matches. No generator is required for either profile.

```c
int score_matches(uint64_t encoder, const mev_match *matches, size_t count,
                  const char *question, const char *passage, int32_t *margin) {
    const mev_alignment input = {encoder, matches, count};
    return mev_evaluate(MEV_ALIGNED_V1, mev_aligned, &input, question, passage, margin);
}
```

The [test](test_evidence.c) includes two measured six-token alignments and the associated text. They produce margins of `4068` and `-12680`. With precomputed features, the first result can also be reproduced directly:

```sh
build/host/moltar-evidence --aligned 1 1 1 1 1 1 1 0 0 0 \
    0.9394925534725189 0.9184281826019287 0.9621520638465881 0.01618070857555785 \
    0.8333333333333334 1.041453874828161 0.9394925534725189 0.9394925534725189
```

### Raw feature order

Use unstandardized values. Exclude the initial MaxSim ranking score printed by Moltar's training tool. See [features.c](features.c) for exact tokenization, sentence boundaries and tie handling.

| Index | Value |
|---|---|
| 0–2 | Any sentence with a number and compatible unit (a number suffices for counts), maximum sentence subject coverage, any number |
| 3–6 | For a compatible sentence: any subject term matched, subject coverage, first and last subject-term match flags |
| 7–9 | Negation, conflicting time marker, matching time marker for that sentence |
| 10–13 | Mean, minimum, maximum and population standard deviation of best-token cosines |
| 14 | Distinct matched document rows divided by question-token count |
| 15 | `log1p(sum(abs(successive row differences)) / question_token_count)` |
| 16–17 | Features 0 and 4 each multiplied by feature 10 |

Features 1 and 4 are fractions in `[0,1]`. The other eight lexical values are binary. The scorer checks dimensions, finite values, ranges, coverage denominators and endpoints, bounds on the cosine statistics, a common feasible token count for row fraction and displacement, and the two interaction terms. These are necessary checks with rounding tolerances. A provider must still supply the correct features for the question and passage.

`mev_score` computes `floor(1000 × (bias + weighted sum))`. Margins are signed scores, with no probability calibration. Keep IEEE floating-point checks enabled. The implementation rejects compilers advertising fast-math or finite-math-only. For precomputed vectors only, compile `score.c` and optionally `policy.c` with `moltar_evidence.h`, `text.h` and both weight headers. Text and match extraction live in `features.c`. The optional guarded decision additionally needs `guard.c`, `words.h` and `policy.c`.

### Decisions and limits

Pass only successful scores from the same profile to `mev_decide`. Highest margin wins, first on ties. The aligned interval is **[−1726, 2069]** and the lexical interval is **[−1061, 1019]**. Inside the inclusive interval, defer to review. Below it, abstain. Above it, select the highest-scoring candidate. Only `MEV_SELECT` sets the zero-based index. Keep provider errors and bypasses separate from evidence of absence.

The text-only control classified 308/336 synthetic passages and 15/24 manually reserved passages correctly at the zero boundary. The aligned classifier scored 312/336 and 16/24. These are passage classifications. Applying the lexical decision interval to the 12 transfer questions with missing evidence still selected two inapplicable passages: a thermometer **next to** a cabinet and a distance to a **lookout** instead of a waterfall. Check the original subject, relation, unit and revision before relying on any value.

### Guarded decisions

```sh
build/host/moltar-evidence --guarded 'How much is the pass?' \
    'The pass costs $12.' 'The pass costs $19.'
```

Both passages score `6089`. The ordinary policy selects the first. The guarded policy returns `abstain`, with both margins intact. In C, replace the example's `mev_decide` call with `mev_decide_guarded(MEV_LEXICAL_V1, question, passages, margins, 2, &selected)`. For aligned scores use `MEV_ALIGNED_V1` and the corresponding text. Keep passage and margin order identical. Handle `MEV_BYPASS` separately for questions outside the recognizer. Never use `selected` unless the call returns `MEV_SELECT`.

The guard checks recognized temperature, duration, mass, distance and currency units throughout the request. For example, “Answer in minutes.” after `?` excludes an hours-only passage. Trailing instructions accept a limited set of formatting words and unit names, including abbreviations such as `ft`, `g` and `s`. Unrecognized wording or competing units cause abstention. The guard performs no conversions. Price questions support `$` (USD), `€` (EUR), `£` (GBP) and currency words. Other non-ASCII characters in a price request are rejected. A bare “pounds” in a passage remains ambiguous. These checks leave the fitted features and margins unchanged.

For “How hot is tank C? Answer in Celsius.” a reading for tank A or an unnamed tank is insufficient. The guard also accepts “How hot is tank C in °C?” or “How hot is tank C in C?”. Only the second `C` identifies the scale. The passage must also identify tank C.

For “How many managers supervise engineers?”, both “4 managers supervise engineers.” and “Engineers supervise 4 managers.” have lexical margin `6089`. Guarded mode selects only the first when each is offered alone. The second supports the object question “How many managers do engineers supervise?”. The check retains word order, including auxiliaries and prepositions. It also recognizes limited inventory forms such as “There are 4 valves in the pump.” and “The pump contains 4 valves.” For measurements, “the crate on the cart” and “the cart on the crate” describe different subjects. A fare **from** Rome does not establish the fare **to** Rome.

Mass claims also require a direct measurement of the requested subject, such as “The crate weighs 3 kg.” or “The weight of the crate is 3 kg.” For “How heavy is the crate?”, “The weight on the crate is 3 kg.” and “The crate is on a 3 kg weight.” have the same lexical margin (`6089`) as the direct measurement. The guard rejects both. The reverse check applies too: a question asking for the weight **on** or **in** the crate requires that same relation in the passage.

These are narrow text checks. The count grammar requires a single unsigned integer and uses at most 40 tokens per question body or statement. Changes in inflection, articles or wording can lose a valid answer. The [external controls](../cog-to-cogs/transfer/README.md#roles-and-tool-names) report selection and refusal separately for the lexical and aligned profiles. The checks leave the provider features, thresholds and unguarded policies unchanged.

On both the M4 and Motorola with the pinned encoder, guarded chat withheld all 30 passages with a different unit or subject and selected 18 of 20 matching passages. The two remaining matches (“How heavy is the statue in g?” and “How much is the pass in dollars?”) scored `1746` and `2061`. Both were already in the aligned model’s deferral interval. The [50 requests](../cog-to-cogs/transfer/REPRODUCE.md#check-the-earlier-repeat-records-offline) used six short passages and included wording variants of the same questions. This checks passage selection; it does not grade the generated answers.

This optional check can veto a selection. It never promotes a runner-up or lowers the threshold. It looks for a simple statement with one digit-based value, matching subject words and a compatible unit or counted noun. It checks a limited set of explicit units, signs, past-tense markers and height versus length. Extra words, multiple sentences, competing strong candidates and certain retractions can force abstention. It cannot resolve general contradictions or determine source authority. It can miss valid paraphrases, written numbers, unit conversions, time qualifiers and corrections. A lower-scoring retraction in different words can escape the check. Treat a deferral as a request for review.

**Check retrieval coverage separately.** Identical copies of a claim count as one claim. The C library only sees the passages you supply. In 6/12 trials with five identical chunks and one contrary statement, the retriever returned five copies and omitted the contrary statement. The library accepted all six incomplete lists. With all six sources supplied it abstained in 12/12 conflicts. If retrieval has a limit, check for duplicate text in a truncated result before using a selection, as Moltar does in guarded chat. Near-duplicates and entirely missing sources can still hide a conflict.

The 102 deliberately difficult cases included 60 supported questions, 30 missing answers and 12 conflicts. With **every** candidate supplied to the C API, the guarded policy selected the right passage for 26/60 supported questions per profile and selected none of the 42 unsupported or conflicting cases. It was developed against those examples. In 12 new pairs written after freezing the text checks, it selected 8/12 supported passages with aligned features, 9/12 with lexical features and 0/12 unsupported passages with either. These are small, hand-written tests. On the original manual reserve, each guarded policy retained just 3/12 supported passages.

In a separate 12-question check, appending an explicit denial or retraction left all 18 aligned inputs unchanged in 7 cases. No margin threshold can distinguish two passages with identical features. Keep the source text available to reviewers.

### Caller review example

Guarding still accepts **some conflicts phrased differently**. In one test, a direct 52-minute inspection and “Inspectors need 34 minutes to check the Bracken tunnel” scored `5002` and `1579`. The second passage was in the aligned deferral interval. The guard selected the first. Across six such conflicts tested in two layouts with every passage supplied, aligned guarding selected a side 4/12 times and lexical guarding 2/12.

For a small collection with a known scope, [examples/review.h](examples/review.h) shows how an application can require a complete set of candidates and send uncertain alternatives to a reviewer. Use `review_decision(profile, question, passages, margins, count, total, &selected)`. The caller must check source IDs and ensure the index and scores describe the same snapshot. Pass `SIZE_MAX` for an unknown total. The example leaves `selected` untouched unless the result is `MEV_SELECT`. It defers a proposed selection if any source is missing or if any different passage would independently score in the deferral interval. Never use a deferral or bypass to authorize an answer.

This example is separate from the CLI and chat modes. It selected no side in the 12 paraphrased conflicts with either profile. With every candidate available, it kept 12/12 corresponding controls. With at most five candidates retrieved, it kept 6/12 controls. On the first 60 supported cases it kept 18 aligned and 24 lexical with complete inputs, or 15 and 21 with the five-passage limit. The example was designed after seeing these failures. It still cannot verify claims, detect every low-scoring contradiction or validate the generated answer.

## Research and licensing

Derived from [Moltar](https://github.com/anjaustin/moltar), copyright 2026 Tripp Josserand-Austin. This independent library adds a public provider interface and exports the separately trained lexical control. The **Moltar Research License** requires written permission for commercial use. Include the repository's `LICENSE` when distributing the code. The supplied binaries contain no LFM checkpoint. Check the separate terms for any encoder you deploy.
