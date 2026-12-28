# Can a tiny edit make a better transit assistant?

[Locked design](PROTOCOL.md) · [Full results](RESULTS.md) ·
[Reproduce and verify](REPRODUCE.md) · [Evidence ledger](records/records.sha256)

**None of the three skills passed the isolation test.** The extraction
edit occasionally found the right bus. Protecting the other tasks removed
that gain. In a matched test, bus 148 always left
at 08:46. With the bus listed second, all five direct edits answered
`08:46`. With exactly the same notices reordered to put it third, all
five said `CONFLICT`. The protected edits answered `08` and `CONFLICT`
respectively. These are greedy replies to test rows 29 and 28, counting
from zero.

| Skill trained | Direct edit | Protected edit | Useful edit found? |
|---|---:|---:|---|
| Departure extraction | +3.125 | −2.083 | No |
| Intent classification | −5.729 | −0.521 | No |
| Complete JSON record | 0.000 | 0.000 | No |

Changes are median percentage points against frozen LFM2.5-350M BF16
under paired sampling. Neither comparison method nor either switching
rule passed the [predeclared criteria](PROTOCOL.md) on any skill.

## The primary test: what did protection buy?

Compared with the frozen model, the direct edit gained a median **3.125
percentage points** on sampled extraction (95% interval 0 to +9.58).
It also broke previously correct answers on **20.31% of all intent
trials** and 7.81% of comparison trials. In one example, all five direct
edits changed “Please tell me what hour it sets off” from `TIME` to `STOP`.
All five protected edits kept `TIME`.

Protection cut new intent errors to **1.56%**. Averaging intent and JSON
equally, the planned reduction in new errors was **9.375 points** (95%
interval +5.73 to +13.54). All of that difference came from intent.
Protected extraction fell **2.08 points below frozen** (−3.54 to −0.63).
It got no supported time right in 1,400 sampled attempts. Protection
reduced interference but failed the usefulness test.

**Why an apparent gain on rewrites is misleading.** The direct edit's
median gain on rewritten requests was 5.42 points, entirely from cases
that required declining to give a time. It got **0/700** supported
rewritten departures right. On the original wording it got 114/700:
4/220 with the bus first, 88/270 with it second and 22/210 with it third.
Across both wordings, it never got both members of a reordered pair
right under sampling (0/200). Those counts repeat the same questions
over five fits and two sampling streams.

The sham edit, which excluded random directions before fitting, gained
4.79 points but broke 19.27% of intent trials. A switch that used the
protected edit only where it had helped on profile examples activated
for 140/240 departure prompts in each fit. Across all five fits it
repaired zero sampled answers and lost zero. Keeping the frozen reply
would have scored the same.

## What an app would receive

Suppose three buses leave at different times. A rider asks about one.
If their bus is absent, the assistant should say `UNKNOWN`. If that bus
has two incompatible departures, it should say `CONFLICT`. Two other
buses leaving at different times are no reason to report a conflict.

Here is one of the fresh tests, shortened only by omitting the answer
instructions:

> Bus 790 leaves at 19:55. Bus 657 leaves at 10:12. Bus 846 leaves at
> 18:10. When does bus 790 leave?

The unedited LFM2.5-350M answered **`CONFLICT`**. That was also its answer
to 238 other timetable questions. Of the 240 greedy replies, 239 had a
permitted form and only 39 were right. It gave **no correct time in 140
cases with a clear answer**. Always returning `CONFLICT` would score
40/240. No pair passed on both sides.

| Frozen M4, greedy | Correct response | Both sides correct | First-value rule |
|---|---:|---:|---:|
| Departure or reason to abstain | 39/240 | 0/120 | 44/240 |
| Requested service | 56/96 | 16/48 | 64/96 |
| Complete JSON gate record | 0/96 | 0/48 | 36/96 |
| Number comparison | 21/32 | 5/16 | 16/32 |

**Intent.** The four possible labels were equally frequent. Price requests
were hardest: 6/24 correct versus 18/24 for time and 18/24 for boarding
location. Both first- and last-phrase rules beat the model. Those rules
have a phrase dictionary and ignore which clause says “Ignore” or
“Skip.” The model got 32/48 right on familiar wording and 24/48 on the
same requests rewritten.

**JSON.** Formatting was only part of the problem. On all 48 rewritten
requests, the greedy response put the object inside a Markdown code
fence, quoted the route number and set the gate to `null`. Of those
requests, 36 supplied the gate. Even after looking inside longer replies
and accepting numeric strings, **zero of 72** supported gate requests
across both wordings had both facts right. This extra check gives no
credit in the main results.

The low scores warranted a second decoding check. Recomputing greedy
prefixes one question at a time without padding, cache or edit hooks
matched 455/464 whole replies, including all 240 timetable replies.
Completing the nine divergent cases from scratch changed one grade:
intent fell from 56 to 55. JSON stayed at zero.

## What changed inside the model

Each edit shared 16 learned numbers across four attention matrices. We
measured how much the model's preference for each reference answer
changed under small movements of the weights. The direct edit used
directions with the largest effect on its target. The protected edit
first excluded the eight strongest directions for each other job. Sham
excluded random directions instead. Random used a fixed random basis.

The direct extraction directions captured 99.90% of the measured
departure sensitivity, **93.67% for intent and 96.11% for JSON**.
Protection reduced the latter two to 0.30% and 0.10%, leaving just
13.40% for departures. These percentages describe squared gradients
on profile prompts before training. They do not predict how many answers
will improve. In particular, a model with zero correct JSON records
has no JSON successes it can lose under the new-error metric.

All 60 fits used the same physical update size and the same 64 training
examples per target across methods. We taught the entire reference
answer, including its stop token. This differs from the sampled reward
in the [previous experiment](../isolation/README.md). Each method faced
the same 464 held-out prompts under greedy decoding and two paired
sampling streams. Rewrites share underlying problems and stay together
in the uncertainty estimates. The 776 prompts are synthetic.

## Training specifically for intent

Direct intent training **lost 5.73 points** on the sampled label task;
protected training lost 0.52 (95% interval −3.125 to +1.563). The latter
slightly improved the three named services taken together, but lost
6.25 points on `OTHER`. The benefit rule never saw a positive profile
bucket and therefore left the model alone. The sham control gave zero
valid labels in one fit and 57/96 greedy successes in another. A single
run would have been a poor guide to the effect.

## Training specifically for JSON

**Zero of 5,760 replies** from the 20 JSON fits contained a fully correct
record (96 prompts × three decodes × 20 fits). Of those, 164 had the
required structure: 68 protected and 96 random. **Every one used route
`1`**, even though all route IDs had three digits. The frozen model made
the same mistake in all 28 of its schema-valid sampled outputs. A valid
schema would have let these errors into an app.

The direct JSON edit also broke previously correct answers on 19.27% of
intent trials. Protection reduced this to 2.08% without producing a
single correct record. The benefit rule kept every frozen JSON answer.

## Verification and decision

We reproduced all 60 fits from zero, including their training steps,
coefficient hashes and update norms. The [sealed records](records/records.sha256)
cover 84,912 BF16 test replies, 720 profile replies, 464 separate phone
turns and diagnostics. All 5,568 live switch checks matched the chosen
replies exactly. A second calculation reproduced the paired estimates
and bootstrap intervals. This is exploratory evidence. The earlier
stop decisions stand; no edit was merged or deployed.

## Separate phone result

The Moto G Power 5G ran the **original LFM2-350M Q4_0**, with no edit,
retriever or answer checker. All 464 user turns matched the M4 input
tokens. It passed 0/240 departures, 17/96 intents, 0/96 complete JSON
records and 12/32 comparisons. Its median time for a timetable reply
was 727 ms; peak process memory was about 448 MiB. Loading, tokenization
and context reset are outside that timing.

The phone often started explaining. **233/240** timetable replies ran
out of the 24 tokens without a stop. No completed reply followed the
time contract. On the 140 clear cases a clock time appeared in 49 replies;
the first one mentioned was correct in 25. On 72 supported gate requests,
15 answers contained a complete object with the right route and gate
inside longer text. These are diagnostics of the visible output, not
usable exact responses. This cap and prompt differ from earlier Moltar
studies. Comparing these systems cannot isolate quantization, hardware
or model version.

## What this says about using the model

A literal parser passed all 464 prompts. It knows both grammars and every
intent phrase. It sets a useful standard for a fixed input format; free
text outside those grammars remains untested. Requiring the generator and
parser to agree accepted 116/464 M4 and 29/464 phone replies. All accepted
answers were correct because the parser was perfect **on this panel**.
The rest deferred. This is a simulated check, separate from Moltar's
production reader.

For a timetable in a known format, use code to match the route, check
conflicting notices and serialize the record. The experiment only tested
one family of instructions, two wordings, one small update size and two
model checkpoints. It cannot establish that the model lacks these skills
in general or that a different training recipe would fail.
