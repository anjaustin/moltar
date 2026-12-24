# Can growing context change which new words GEN expects?

**Yes, with a small gain on the actual text. Free responses still lose
their subject.** On 35,190 WikiText-2 decisions where the [ordered
reader](../probability/README.md) had only two ways to set relative
odds, using the growing prefix saved **1,706.54 bits** over freezing
the set scores at the prompt. Both readers agreed on the opening
decision for all 1,893 prompts. The gain came after the prefix grew.

[Plan](PLAN.md) · [Circuit](sets.cpp) · [Measurements](results.json) ·
[Standalone generator](generate.py) · [Reproduce](#reproduce)

## RAW — later and next are different events

In the original training rows, look after the first `Michigan`. Of
84 such rows, 10 later contain `Department`, six contain `Transportation`,
11 contain either and five contain both. The observed joint proportion
is seven times the product of the marginal proportions. After `Michigan`
then `Department`, `Transportation` comes next **0/10** times and later
**5/10** times. All five go through `of`.

For another view, record the letter-containing units observed when
each cue was among the preceding 16 distinct units. The two lists
share 192 outcomes. Only 60 occurred with **both cues present at the
same decision**. This [training example](measure.py) illustrates the
difference between two lists and a joint observation. The learner
receives no named cues, word classes or special cases.

## NODES — how GEN uses its private keys and values

The new state belongs to the experimental GEN. Its keys are distinct
units of the literal prefix. Each value points to the completed training
rows that contained the key. This experiment does not invoke LFM2 or
read its neural attention cache. MEM continues to see only external
input. It can supply one initial forecast in a separate process.

1. On first seeing a key, add its weight to each row in its list. The
   weight is the difference in bit lengths between the number of nonempty
   training rows and the number containing the key. Unknown units keep
   their literal identities but have no postings. Repetitions update the
   ordered history without voting again.
2. Select the row with the highest positive sum, earliest on ties.
   The selected row supplies evidence that its members occurred together.
   A partial match is sufficient, so it need not contain every cue.
3. Form `N`: known units absent from the current prefix that have never
   followed its last unit in training. Require a known last unit and
   exclude END. `S` is the subset of `N` in the selected row with
   positive weight. Recompute it at every step.
4. Before each observation, commit the proposal and two learned gate
   states. Conditional on the next unit belonging to `N`, ask if **any**
   member of this `S` will occur from this step through END. Given that
   event, ask if a member is due **now**. These are overlapping suffix
   questions. Resolve each original proposal at END using the external
   row, update the gates, then store that row and its adjacent pairs.

The [plan](PLAN.md) specifies the shared classes and smoothing. The
gates use different features. Their product is the model's share for
`S` inside `N` on the corpus depth-zero route. These gates estimate
one set event and its timing; they do not learn a joint distribution
over all subsets. Given `y` in `N` and base counts `c`, the conditional
corpus draw is

```text
q = future_gate × now_gate
P(y | N, base) = q × c(y)/c(S)                      if y is in S
                 (1−q) × c(y)/(c(N)−c(S))           otherwise
```

Redistribution requires two experienced gates and two nonempty parts.
The sum stays one. Keep the original ticket if it belongs to the drawn
part, otherwise draw within that part. The ordered suffix, copying,
spelling and END probabilities at a given prefix are unchanged. A
different sample or consumption of random draws can change later output.
Generated text changes only the current sequence's private state.

We trained the new circuit from blank on all 36,718 raw rows in order,
using the original sealed `single` reader for generation. Of 412,090
eligible training targets, 407,928 had a proposal. A member appeared by
END 353,227 times, including 70,008 immediate hits. Training populated
500 future classes and 1,132 timing classes. The added checkpoint is
11,287,896 bytes. Training the set component took 23.933 seconds inside
the measured loop on this host.

## REFLECT — where did the gain come from?

`off` disconnects the new circuit. `fixed` freezes the row scores after
the eight-word prompt, while `growing` lets each new key contribute.
Both still remove used units, check the latest adjacency and update the
ordered history. Both use the same gates trained with growing prefixes.
This measures the effect of freezing the row scores at read time. We supplied
the real preceding text for the likelihood comparison.

| Reference positions | Units | Off, bits/unit | Fixed | Growing |
|---|---:|---:|---:|---:|
| New known unit on an unseen pair | 35,190 | 15.947287 | 15.932236 | **15.883741** |
| All others, including END | 163,964 | 7.475929 | 7.475929 | 7.475929 |
| Entire continuation | 199,154 | 8.972796 | 8.970136 | **8.961568** |

Growing improved 1,011 continuations against fixed, worsened 653 and
tied 229. It increased the reference probability at 13,090 positions
and decreased it at 20,220. The increases were larger in aggregate.
All 163,964 outside the target group agreed exactly.

The following breakdowns use the same recordings. Of the 1,706.54 bits,
982.09 came on 23,247 positions where both readers intervened, 724.79
on 11,909 where only growing intervened, and −0.34 on 13 where only
fixed intervened. Neither acted at 21. Targets containing letters
accounted for 1,560.29 bits. The winning row changed on 31,087 positions.

| Where was the reference? | Positions | Bits saved by growing vs fixed |
|---|---:|---:|
| In growing's set only | 2,465 | +3,885.38 |
| In fixed's set only | 1,239 | −1,608.96 |
| In both | 2,348 | +649.54 |
| In neither | 29,138 | −1,219.41 |

The first gain and loss in membership both occurred in validation row
9. After `is the " crusher " , and has`, the new set contained `rounded`.
Its probability rose from 0.000002480 to 0.000012368. Six units later
the same change in selected row excluded `;` after `crushing prey`.
Its probability fell from 0.003574 to 0.000851.

**The gates overpredicted membership.** On 35,156 active growing
decisions, the future probabilities summed to 31,947.08 and the observed
count was 30,201. The next-unit shares summed to 6,149.18 and the
reference landed inside 4,812 times. Mean squared error for immediate
membership fell from 0.119692 with the original ticket shares to
0.112266. The two readers can pose different set questions on the
same prefix, so a direct comparison of their membership rates alone
cannot decide which better predicts the actual unit.

One seeded draw per nonblank observation gave 18,924 literal hits with
sets off, 18,953 fixed and 18,944 growing out of 213,886. Growing gained
29 and lost nine against off. Frozen MEM's deterministic score remains
38,492. The optional point handoff still commits 1,410 wrong openings;
the finite losses above apply to GEN without that commitment.

## SYNTHESIZE — what happens when GEN supplies the next key?

All 30,288 free runs of the two set readers, with and without the
handoff, reached END naturally. No length limit, repeat penalty, forced
ending or reranking was used. Neither reader matched any of the **1,730
complete body continuations** on any seed. All exact matches were headings.

| Primary seed, 1,893 prompts each | First correct | Through five | Exact | Distinct | Reused | Immediate repeats |
|---|---:|---:|---:|---:|---:|---:|
| Real continuations | | | | 23.36 | 1.53 | 0.09% |
| Off | 198 | 2 | 21 | 23.30 | 1.19 | 0.34% |
| Fixed | 201 | 2 | 21 | 23.01 | 1.21 | 0.32% |
| Growing | 201 | 2 | 21 | 23.22 | 1.22 | 0.32% |
| Off + MEM | 406 | 3 | 29 | 23.01 | 1.15 | 0.39% |
| Fixed + MEM | 406 | 3 | 29 | 22.85 | 1.17 | 0.32% |
| Growing + MEM | 406 | 3 | 29 | 22.96 | 1.17 | 0.37% |

Through five has 1,737 eligible prompts. The [original lexical
measure](../meta-plasticity/document/topic.py) scores reuse of distinct
prompt words among the first 30 known letter-containing words. On the
1,801 common scorable handoff prompts, growing reused more than fixed
on 333, fewer on 346 and the same on 1,122. The repeat guard still fails.

| Growing + MEM seed | Emissions | First correct | END with letters | Unseen / known pairs | Distinct | Reused | Repeats |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | 228,011 | 406 | 1,805 | 50,210 / 221,916 | 22.96 | 1.17 | 0.37% |
| 2 | 218,664 | 409 | 1,805 | 48,615 / 212,957 | 22.79 | 1.14 | 0.33% |
| 3 | 231,747 | 406 | 1,801 | 51,111 / 225,553 | 22.87 | 1.15 | 0.41% |
| 4 | 223,639 | 408 | 1,795 | 49,440 / 217,780 | 22.78 | 1.17 | 0.30% |

In a post-run trace of seed 1 with the handoff, the leading row changed
12,297 times across 1,706 responses. Moving a draw into the selected set
reinforces that row: the new key adds its weight to the winner, and at
most that much to each competitor. All 5,283 such moves preserved the
winner at the next step. Another 1,831 draws moved out of the set. A
repeated key cannot reinforce the winner again.

We [accounted for the winner's score just before END](preserve.py)
by the first source of each distinct key. On 1,598 of 1,893 primary
handoff responses, generated keys contributed more than the prompt
and MEM forecast combined. Eight tied and 287 had less. Seeds 2, 3
and 4 gave 1,582, 1,604 and 1,582 generated majorities. Longer
continuations offer more opportunities to add keys. This count shows
where the evidence came from; it cannot establish what caused drift.

The first prompt ended `European lobster`. At output four the circuit
changed `either` to a quotation mark and raised row 34,694's score from
46 to 48. Its set included `carapace`, `lobsters` and `Atlantic`. Of
60,284 tickets, the quotation mark held 6,896 and `carapace` held two.
The response began `) rises harmolodics " the previous year .`
**Evidence selected a relevant row, but within a set the old relative
ticket counts still govern the draw.** This leaves open how to learn
which member fits the current relationship, and how to distinguish the
prompt's evidence from the consequences of GEN's own choices.

## Reproduce

Use the [archived parent runs](../REPRODUCE.md) under their original
paths and the pinned Python/PyArrow environment. Supply fresh paths for
outputs. The recorder verifies the original prompt boundaries, data,
checkpoints and hashes. The official test split stays reserved.

```sh
B=build/cog-to-cogs
P="$B/wikitext2/env/bin/python"
S=research/cog-to-cogs/sets
R="$B/wikitext2-sets-reproduction"
"$P" -IB "$S/run.py" learn "$B" "$R"
"$P" -IB "$S/verify.py" training "$B" "$R"
"$P" -IB "$S/run.py" record "$B" "$R"
"$P" -IB "$S/verify.py" inference "$B" "$R"
"$P" -IB "$S/measure.py" "$B" "$R" "$R/results.json"
"$P" -IB "$S/generate.py" "$B" "$R" --arm growing --handoff --seed 1 \
  --prompt ' Homarus gammarus , known as the European lobster'
"$P" -IB "$S/wiring.py" "$B" "$R" "$R/logic"
"$P" -IB "$S/preserve.py" "$B" "$R" "$R/results.json" "$R/verified"
```

The [arithmetic replay](verify.py) uses global bit planes and reselects
the winner across all rows. It checked 2,136,211 commitments, both
learned tables, 445,144 observed decisions and 3,687,473 free decisions.
The largest relative probability difference was 2.11 × 10⁻¹⁵. All nine
disconnected recordings matched the old generator byte for byte. In
reverse prompt order, the standalone generator reproduced all 11,358
seed-1 responses across the six configurations.
AddressSanitizer and UndefinedBehaviorSanitizer builds reproduced both
set readers' observed outputs and traces.

These are host simulations. The integer circuits and the bit-plane
adders update the scores. The [second implementation](wiring.py)
expands the block selection and tie handling into [fixed
wires](lanes.h) and switch cells. All 20 input patterns across the
three cells ran on the literal tick simulator. Repeating training with
their compiled logic reproduced the entire commitment log and checkpoint
byte for byte. All 36 set-reader output and trace files also matched.
Sparse address lookup, storage, row
management, scheduling and compilation still use host code. The class
definitions, timing and update rules were supplied. The checks use
previously examined validation text and the same investigator.
Independent replication and human assessment remain open.

Local run: `build/cog-to-cogs/wikitext2-sets/`. The `verified/`
directory holds the archive, its SHA-256 sidecar and `verification.json`
with the reverse-order, final score and switch replay checks. Duplicate
outputs of the switch replay are stored once.

Data: [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext),
`wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`.
WikiText by Merity, Xiong, Bradbury and Socher; Wikipedia contributors,
[CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) and GFDL.
