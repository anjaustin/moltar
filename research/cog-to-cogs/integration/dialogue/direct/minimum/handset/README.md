# What did the Moto need to remember from one lesson?

**The phone kept 50 signed votes, an empty vocabulary and no stored
answers in an 868-byte checkpoint.** After a fresh process loaded it,
the reader still answered the training question and both questions in
the [earlier transfer example](../README.md#reflect--does-the-question-change-the-answer).
The two validation answers required clearing dialogue history. With
history retained the reader missed both.

[Plan](PLAN.md) · [Measurements](results.json) · [Decision traces](trace.json) ·
[Follow-ups](followups.json) · [Reproduce](#reproduce)

**Follow-up:** [Keeping the current question visible](access/README.md)
recovered both answers with history retained. Across 25 additional
lessons, the experimental reader improved on ordinary history but
still scored below reset.

## RAW — train and reload on Android

We ran the corrected C++ reader on the ARM64 CPU of a Moto G Power 5G
(2023), Android API 34. The host staged the executables and input tapes.
The phone trained from blank, saved the weights, made the intervention
copies and ran inference. It received no host checkpoint or validation
answers. This uses the existing software implementation of the switching
fabric, including the supplied features, indexing, storage and tie rules.
The experiment did not use LFM2 or an accelerator.

The sole lesson was training turn 2 of Stanford CoQA, isolated without
evidence offsets. Asked what the library was for, the blank reader
committed “the.” After receiving “research” and reloading the checkpoint,
it chose sentence 5, word 6: “research.” The training forecast, feedback,
checkpoint and both validation reply files matched the original host run
byte for byte. The separate explicit one-bit adder and selector build
also reproduced them.

## NODES — separate the sentence choice from the word choice

Each row used the same 7,983 questions in 500 familiar validation
conversations. **Normal** keeps the reader's own dialogue history.
**Reset** clears history at each question. The final two columns count
reset conversations containing at least two distinct questions answered
correctly with distinct content answers. The stricter column also
requires a passage absent verbatim from training and two answers absent
from the entire training answer set under both normalizations.

| Readout | Nonzero votes | Normal exact | Reset exact | Pair | Strict pair |
|---|---:|---:|---:|---:|---:|
| Blank | 0 | 54 | 54 | 0 | 0 |
| Neither bank, vocabulary retained | 0 | 54 | 54 | 0 | 0 |
| Attention alone | 33 | 45 | 50 | 2 | 0 |
| Opening alone | 62 | 47 | 47 | 1 | 0 |
| Both banks, original | 95 | **73** | 86 | 6 | 1 |
| Only addresses containing a word ID | 45 | 50 | 49 | 4 | 0 |
| Only addresses without word IDs | 50 | 68 | **87** | 5 | 1 |
| Same 50, vocabulary and length counts removed | 50 | 68 | **87** | 5 | 1 |

On **78 of the original 86** reset successes, attention alone, opening
alone and neither all missed. With history, that count was 61 of 73.
Keeping both learned choices mattered even though each alone scored
below the blank reader. Effects with history include changes to the
reader's earlier replies.

The [projection](project.cpp) took the existing signed weights unchanged.
The original checkpoint used 6,064 bytes and included 143 lexical entries.
Removing all word-specific and zero weights left 5,120 bytes. Removing
the lexicon and unused pooled length counts left 68 bytes of framing
and 50 entries of 16 bytes each: 24 attention votes and 26 opening votes.
The last two rows produced identical reply files, including all pointer
locations. The compact reader still builds a working vocabulary from the
passage and questions at inference.

The compact and original readers made different choices. With reset
history, 1,879 replies changed, gaining 13 correct answers and losing 12.
With history retained, 2,582 changed, gaining 14 and losing 19. Every
recorded validation reply ended naturally after one unit. No condition
answered a whole conversation correctly. The best constant answer
would match 874 questions.

## REFLECT — why “ducklings” and “favorite” survived

In conversation 450, turns 2 and 10 asked “SHe had some new what?”
and “he said it was his what?” Here are the exact reset outputs.
The supplied lexical selector also favored sentences 2 and 23.

| Votes in use | Turn 2 | Turn 10 |
|---|---|---|
| Blank | david | david |
| Attention alone | she | it |
| Opening alone | to | to |
| Word IDs only | and | and |
| Both banks, original | ducklings | favorite |
| Compact | ducklings | favorite |

The compact reader made four strict choices. For “ducklings” its
sentence won **3 to 1** and the word won **6 to 4**. For “favorite”
the scores were **5 to 1** and **3 to 2**. All three words, including
“research,” have 8–15 characters and are absent from their questions.
Both features earned a positive vote in each winning opening. The
third vote for “favorite” came from its distance to a question word on
the left. The [trace](trace.json) lists the feature numbers and signed
votes for each winner and runner-up, using the [reader's feature
definitions](../../features.h).

With history retained, the compact reader selected sentences 6 and
14 instead. In both contests at least two sentences tied at the top.
Across all 87 correct reset answers, only 55 had a unique winner at
both decisions. The compact reader chose the same sentence as the
supplied lexical selector on 5,578 turns, including 79 of the 87
successes. These features already supply considerable information.

Of 39,383 eligible question pairs in reset mode, the compact reader
got both right in six pairs across five conversations. One other pair
would have been correct had its replies been exchanged. Among 15,968
strict pairs, it got one right and zero with replies exchanged. This
is a descriptive check of the recorded replies. The pairs overlap and
the example was already known.

### Why retaining history changed the answer

In a [post-run analysis](followups.py), we reconstructed both observed
sentence rankings. All 500 first replies agreed. On the 7,483 follow-ups,
retaining history changed 3,994 selected sentences and 3,907 answer
words. Every word change followed a sentence change. Of the follow-ups,
43 were right in both modes, 34 were lost and 15 were gained.

**Eight of the 24 attention votes could only fire on a first turn.**
Two use field 2, where the stored turn number has bit width zero.
Six use fields 14, 16 and 18, where a zero distance code means no
previous sentence. An actual prior sentence always gives a positive
code, even if the two sentences coincide. Every vote matched at least
one candidate somewhere among the first turns. Exactly 16 did across
all follow-ups with history.

For each changed choice, compare the reset winner's score with the
ordinary-history winner's score. On 32 of the 34 lost answers, the
eight first-turn votes had favored the correct reset winner. They also
favored the incorrect reset winner on seven of the 15 gains. Other
scores changed too. In the “ducklings” example the margin of sentence
2 over sentence 6 fell from +2 to −1. Losing the first-turn votes cost
two points; the change in turn distance cost one. For “favorite,”
sentence 23 went from +8 to −1 against sentence 14. Four points came
from the first-turn votes, two from the lexical selector, two from
accumulated question evidence and one from turn distance. These are
differences in recorded scores. They do not establish how many replies
an alternative learning rule would recover.

## SYNTHESIZE — what transfers

For this lesson the labeled and initially chosen alternatives are fixed
before any vote changes. If `P` keeps features addressed without word
IDs, applying it to the first correction gives

```text
P(target − chosen) = P(target) − P(chosen).
```

The [offline calculation](trace.py) built the 50 votes directly from
those two feature differences, then independently reproduced all 15,966
compact sentence and word selections across the two history conditions.
This identity explains why the lesson can leave a useful preference
without retaining a word list. It does not imply that deleting word IDs
after many lessons is equivalent to training without them: earlier
changes can alter the next winner.

The [device timer](clock.cpp) measured the entire child process including
launch, tape reads and file writes, excluding ADB. The original one-turn
training process took 21,999,693 ns. A compact reset pass over all 7,983
questions took 908,941,538 ns with 4,164 KiB peak resident memory.
These are single observations. The 868 bytes cover the saved checkpoint
alone. The executable, working memory and input passage are separate.

## Reproduce

Use the pinned [parent artifacts](../README.md#reproduce), including
`dialogue-02`, `direct-02` with its cell replay, `minimum-01` and the
original `build/cog-to-cogs/natural/device.py` helper. The phone build
used [Android NDK r27d](https://dl.google.com/android/repository/android-ndk-r27d-darwin.zip)
for Darwin (archive SHA-256
`e69092f9d2bfa5d1199039980a14eb91c03cc971ab5c6968fc08a8e6b84e7bb7`).
Set `ANDROID_NDK` to that NDK directory. Use the repository's Android
Platform-Tools wrapper, one USB-connected `devonn` handset at API 34
with ordinary shell UID 2000, and a new local output directory.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
D=research/cog-to-cogs/integration/dialogue/direct/minimum/handset
O="$B/minimum-phone-repeat"
"$P" -IB "$D/capture.py" prepare "$B" "$O" "$ANDROID_NDK"
"$P" -IB "$D/capture.py" collect "$B" "$O"
"$P" -IB "$D/recount.py" "$B" "$O" "$O/results.json"
"$P" -IB "$D/trace.py" "$B" "$O" "$O/results.json" "$O/trace.json"
"$P" -IB "$D/followups.py" "$B" "$O" "$O/results.json" "$O/trace.json" "$O/followups.json"
```

Only `collect` contacts the phone in this sequence. It uses a new private
directory, checks ownership and inventories, then removes the directory
in a `finally` block. If transport fails during cleanup, use
`"$P" -IB "$D/capture.py" cleanup "$B" "$O"` with the same device and local ownership receipt.
Keep raw replies, passages, models and device records local.

The measured capture is `build/cog-to-cogs/minimum-phone-01`. For an
offline replay use that directory for `O` and run the final three commands
with unused output paths. The [recount](recount.py) verifies all 45
outputs, reconstructs all six projections, replays 30 inference files
on the host and checks both scorers. Twenty complete validation passes
covered 159,660 turn records, including controls and replays. The handset
cleanup receipt confirmed removal of the 53 staged and generated files
and owner marker. Its temporary directory listing, ADB forwards, service
states and checked settings matched the initial snapshot.
