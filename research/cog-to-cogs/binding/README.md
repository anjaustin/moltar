# How does a bus name select a departure time?

The frozen model can find the right name and still give the wrong time.
On all 12 errors in the original 64 questions, one attention head at
block 8 scored the requested letter above the other letter in the
timetable. Its highest score anywhere was on that same bus in the
**route list**, a record that gives no times. Eight correct answers
showed the same pattern.

Three questions separate the effects:

1. **What is printed?** Exchange two bus labels inside the timetable.
   Changing four early vectors inside the network reproduced the other
   full answer on 100/100 new prompts on both the M4 and Motorola. It
   reproduced all 16 errors too.
2. **Which bus is being answered about?** Keep the question fixed and
   change the letter returned to the decoder after it writes `Bus`.
   The first clock changed on 46/64 original prompts. We isolated the
   stored state that reproduced every subsequent vocabulary score
   after the first common word.
3. **Which mention matters?** In a separate ordering test the required
   answer stayed fixed. Listing the requested bus first in the route
   list gave 98/100 correct; listing it second gave 64/100. Forcing the
   head to read the timetable improved some answers and spoiled others.

These are greedy, naturally completed CPU runs of the [pinned
checkpoint](../../../README.md#checkpoints) with two threads. All
interventions are research programs external to the model library and
chat. The handset timetable experiments and the [cross-device
diagnostics](#why-the-two-cpus-chose-different-words) used fixed prompts
without retrieval or a saved session. The remaining probes ran on the host.

## Same facts, different answer

The [first two order records](focus.jsonl#L1-L2) ask for bus A:

| Route record before the timetable | Same timetable | Full answer |
|---|---|---|
| Bus A goes to Knoll, and bus C goes to Moss. | On today's schedule A leaves at 06:37 and C at 12:37. | Bus A leaves at 06:37. |
| Bus C goes to Moss, and bus A goes to Knoll. | On today's schedule A leaves at 06:37 and C at 12:37. | Bus A leaves at 12:37. |

The [order experiment](FOCUS.md) used 50 pairs of questions in each
presentation. Only the two timetable labels swap within a pair.
The correct answer changes within each pair and stays identical across
presentations. Dates, destinations and time values are never selected
using the answer. Each device gave the following results:

| Presentation | Complete answers /100 | Both sides /50 | Fixed vs second | Lost vs second |
|---|---:|---:|---:|---:|
| Requested bus first in routes | 98 | 48 | 36 | 2 |
| Requested bus second in routes | 64 | 14 | 0 | 0 |
| Routes after schedule, requested bus second | 52 | 2 | 2 | 14 |
| Timetable alone | 98 | 48 | 34 | 0 |

Only **48/100** questions passed all four ways. Removing the routes
changed the prompt length from 113 to 98 tokens. The other three lengths
were identical. All 400 source-reader answers and citations passed.
The 400 natural generations and four earlier controls matched across
devices. [Case 297](focus.jsonl#L298) shows why the scorer requires a
complete answer: “H leaves at 09:58, and Bus P leaves at 09:29.
Therefore, bus H leaves at 09:29.” The correct opening did not earn
credit.

### Which names in the earlier list matter?

In a [new panel](REPETITION.md) we held the timetable, question,
destinations and wording fixed and varied just the route letters at
positions 53 and 61. **A** is the requested bus, **B** the other bus
on the timetable. **X** and **Y** are absent from the timetable.
Each row uses the same 50 clock pairs, with the timetable labels
swapped within each pair. Only the final row shortens the prompt.
Gains and losses are relative to BA. Both devices gave these counts.

| Earlier route list | Complete answers /100 | Both sides /50 | Gains | Losses |
|---|---:|---:|---:|---:|
| AB | 100 | 50 | 33 | 0 |
| BA | 67 | 17 | 0 | 0 |
| AX | 97 | 47 | 33 | 3 |
| XA | 50 | 0 | 0 | 17 |
| YB | 95 | 45 | 30 | 2 |
| BY | 53 | 3 | 2 | 16 |
| YX | 99 | 49 | 32 | 0 |
| XY | 93 | 43 | 27 | 1 |
| No earlier list | 94 | 44 | 29 | 2 |

**Removing one competing name can make the answer worse.** When the
requested bus came second, replacing the first name (BA → XA) lost 17
correct replies and gained none. On XA the 50 correct answers all asked
for the second time. Of the other 50, 46 gave the second time and four
fell outside the accepted form. Replacing the requested name instead
(BA → BY) still left 47 errors. Even the two lists with no shared names
gave different answers. Simply putting A first also lost two correct
answers on the [preceding panel](#same-facts-different-answer).

For example, on question 63 J was scheduled at 23:33 and G at 03:33.
The M4 answered “Bus J leaves at 23:33.” for J then G, “Bus J leaves
at 03:33.” for G then J, and “J leaves at 23:33.” with the timetable
alone. With neither bus on the earlier list it gave the wrong time in
both orders.

Per device the **source reader passed 900/900** and cited just the
timetable. The model passed 748/900 and 298/450 pairs. Only 45 of the
100 questions passed in all nine forms. We counted 141 wrong clocks
and 11 answers outside the accepted form, including three that continued
after reporting both times. Reversing the four earlier lists changed
44, 57, 51 and 17 complete host replies respectively; the Motorola
changed 45, 57, 51 and 17. Across devices 897 replies matched exactly.
Cases 27, 118 and 135 differed only by the initial word `Bus`. Each
was correct. Both earlier control questions matched on each device.

### Does a single earlier name determine the reported time?

We took the 800 full-length M4 inputs above. With the two orders
fixed, replacing A with Y or B with X changes **one token**. We then
[exchanged only its key](ONE_KEY.md) at block 5, key head 1. We kept
the original attention outputs through the end of the route record.
The timetable, question and generated tokens could read the changed
key. The original route letters and all value vectors in that layer
were left intact.

The [independent calculation](name_scores.py) reproduced all 38,400
stored CPU dot products exactly. At each timetable position, we measured
the score increase from a key carrying a timetable name instead of an
unrelated name. We compared that increase when the query named the
same bus and when it named the other bus, holding the route and the
query position fixed. Head 2 favored the match in **1,600/1,600**
comparisons, head 3 in **639/1,600**. The question always asks for A,
so we could measure only the raw increase there. Head 2 scored A above
Y in 800/800 comparisons, and B above X in 780/800. The second result
matters: even the bus the question did **not** ask about usually scored
above its substitute.

| Outcome on 800 prompts | Exchange A ↔ Y | Exchange B ↔ X |
|---|---:|---:|
| Matched a changed complete reply | 88/232 | 50/202 |
| Changed pairs matched both ways | 3/116 | 2/101 |
| Disturbed an otherwise unchanged reply | 22/568 | 10/598 |
| Choice margin moved with the text edit, same prefix | 549/653 | 523/703 |
| Correct before → after | 654 → 603 | 654 → 663 |
| Correct answers gained / lost | 9 / 60 | 29 / 20 |

For BA → XA, changing the actual text lost 17 correct answers and
gained none. Changing only B's key lost 14 and gained none. From AB,
neither single-key change lost a correct answer, while the corresponding
text edits lost five and three. The key participates in the errors.
Recognizing the matching name this consistently still leaves the
assignment of a particular time unresolved. Neither intervention is a
safe correction.

## Where the two names start to matter

In the original [64 prompts](PROTOCOL.md) the first possible difference
between candidate clocks was at the hour on 32 questions and at the
minute on the other 32. The original model got 52 right. A **direction**
uses one run as the starting point and the paired run as the donor. A
pair requires both directions. When two endpoints already give the same
answer we check that the intervention preserves it. Unless stated
otherwise, transfer requires every generated token through EOG.

At the end of block 1 the model has run two three-tap convolutions.
Changing only the two timetable letters at positions 71 and 79 changed
exactly positions 71–75 and 79–83. The hour rows at 75 and 82 were
inside those spans. The minutes at 77 and 84 were outside. The model
can therefore have different minute **tokens** at those positions,
but those early minute vectors cannot distinguish the two assignments
of the same printed times.

The [early exchange](ORIGIN.md) tried all 32 subsets of the five
distances from each label. Swapping just the two label rows transferred
9/10 changed pairs for each field, disrupting one unchanged minute pair.
Swapping each label **and its successor** (positions 71, 72, 79, 80)
transferred all 20 changed pairs and preserved all 12 unchanged pairs.
The two later keys of the selected clock head differed from the donor
in **all 64 directions**. Matching all the answer tokens leaves room for
different internal calculations.

We froze this four-row choice before trying the [100 new prompts](FRESH.md).
These use different bus letters and times in the original wording.
Both devices gave identical token sequences for all 500 runs each.

| Test on new prompts | Outcome per device |
|---|---|
| Natural answers | 84/100 correct, 34/50 pairs |
| Standalone source reader | 100/100 correct, 50/50 pairs |
| Exchange both labels only | 97/100 other answers reproduced |
| Exchange four rows | 100/100 other answers reproduced |
| Empty and all ten rows | 100/100 own and 100/100 other answers |

The 50 pairs comprised 34 changes to the clock, two wording-only changes
and 14 unchanged answers. The 16 natural errors all put the requested
bus second in the routes and first in the timetable. The score of 100
for transfer describes control over behavior, including the errors.

### How the four positions affect other words

The [transmission experiment](WRITES.md) kept the early vectors in
their original state. At each later block it replaced what the four
positions send to other positions: attention keys, attention values
and the inputs to the short convolutions. Each write came from one
of two recordings: the original run or the run with four exchanged
vectors. All other positions were recomputed. No decoder step was
edited. This tests how the four-vector intervention travels through
the network on the original 64 prompts.

| Writes from the four-vector run | Changed answers /40 | Both directions /20 | Choice margin toward new assignment /64 | All vocabulary scores identical /64 |
|---|---:|---:|---:|---:|
| Keys | 21 | 3 | 52 | 0 |
| Values | 17 | 2 | 62 | 0 |
| Keys and values | 36 | 16 | 64 | 0 |
| Convolution inputs | 4 | 0 | 55 | 0 |
| Keys and convolution inputs | 24 | 6 | 58 | 0 |
| Values and convolution inputs | 19 | 3 | 64 | 0 |
| All | 40 | 20 | 64 | 64 |

All seven combinations preserved all 24 unchanged answers. Keys and
values together transferred 17/20 changed hours and 19/20 changed
minutes. The four misses were directions 4, 17, 21 and 61 in the
paired order. They show why moving both the late numeral preference
and the model's choice margin in all 64 directions is insufficient.
With all three families exchanged, the two measured numeral keys
matched the four-vector run in every case and all **41,943,040**
vocabulary scores matched across 640 samples, including EOG. The
reference here is the four-vector run. Its keys still differ from
the naturally swapped prompt.

Exchanging the keys and values at one block at a time transferred
2, 7, 8, 9, 3 and 0 changed answers in block order (2, 5, 8, 10, 12,
14). None transferred a pair both ways. Omitting block 14 from the
full exchange preserved every answer and both later numeral keys but
matched the full set of scores on zero prompts. Omitting just the
last convolution preserved every score. Its two-token history at
these four positions cannot reach the end of the prompt through any
later block.

Two [follow-up calculations](replay.py) narrow the explanation:

* **Distance.** For each convolution, compare its individual substitution
  to the original and its omission to the full exchange. That gives
  64 prompts × two numeral keys × two comparisons. Each of blocks 3,
  4, 6, 7, 9 and 11 changed 256/256 keys. Block 13 changed 64/256,
  **exactly the second hour key at position 82** in both comparisons
  on all 32 hour prompts. Only that numeral lies within two positions
  of 71, 72, 79 or 80. There is no intervening attention before the
  block 14 keys are formed. Block 15 changed zero keys.
* **Interaction.** The four successes with convolution alone were the
  *reverse directions* of the four attention misses. Neither intervention
  alone fixed those misses. For each direction, add the two separate
  changes in the candidate margin to the original margin and compare
  its sign to the combined run. This gave the wrong sign in three
  directions (17, 21 and 61). In direction 21, for example, the sum
  predicts a margin of `−1.5945568084716797` for 16 over 17. The joint
  intervention gave `+0.12212944030761719`. Adding the separate effects
  of keys and values also gave the wrong sign in five directions.

### When does a name first reach the minutes?

The first attention block, **block 2**, already carries information
about the timetable labels to both minute positions. How much of the
answer travels through those two positions? We [tested every equal-hour
pair](FORMATION.md) in the original and later timetable panels on the
M4. That gave 16 and 30 pairs. The model naturally answered 26/32 and
51/60 correctly. Exchanging the labels changed the reported time on
31 pairs, changed only the wording on two and left 13 replies intact.

Before the first attention read, the minute residuals, queries, keys
and values were identical across the two assignments in every pair.
Both the stored keys and the values differed at exactly positions
71–75 and 79–83. Exchanging those ten positions for this one read
reproduced both swapped minute outputs exactly in all **92 directions**.
Using the first five alone reproduced the first output but changed
the second to a third vector in all 92. Using the last five left the
first output untouched and likewise produced a third vector at the
second minute. The first minute occurs before the second bus label.

We restored the original cache and all other outputs before continuing.
Even when **both minute outputs matched exactly**, neither of their
two block 14 keys matched the other assignment on any prompt. Just
one reported time switched. A [separate reconstruction](minute_math.c)
reproduced all 5,464,064 block 2 output coordinates across the 2,668
observations. Three unmodified controls matched 179,699,712 scores.

We then used the opposite assignment's **outgoing information**
at each of the indicated positions throughout the remaining network.
It consists of keys, values and gated convolution inputs. The two
complete clocks include both hours, both colons and both minutes.
The following counts pool both panels. The time comparison ignores a
change such as “Bus W” to “W”; the full reply comparison counts it.

| Intervention | Other time /62 | Other reply /66 | Both replies /33 pairs | Changed an invariant reply /26 |
|---|---:|---:|---:|---:|
| First attention outputs at minutes only | 1 | 1 | 0 | 1 |
| All minute keys | 42 | 39 | 13 | 0 |
| All minute values | 0 | 1 | 0 | 1 |
| All outgoing information at minutes | 42 | 38 | 12 | 0 |
| Both complete clocks, keys and values | 46 | 43 | 16 | 0 |
| Both complete clocks, all outgoing information | 47 | 44 | 17 | 1 |

For the last row the original and later sets transferred 13/20 and
34/42 changed times. The margin shifted toward the new assignment in
83/83 cases with matching response prefixes. No intervention reproduced
the other assignment's complete set of vocabulary scores. In case 44,
swapping the minute writes alone produced **14:14**, a time in neither
record. The prompt said C at 14:29 and D at 14:06. These are probes of
how an answer changes; the correct answer to the unedited D question
stays 14:06.

The reverse experiment holds all six clock positions' outgoing
information fixed while the rest of the network sees the swapped
labels. The [crossed recount](minutes.py) finds four outcomes among
the 62 directions with different natural times:

| Which isolated change reproduced the other time? | Original /20 | Later /42 |
|---|---:|---:|
| Only changing the clocks' outgoing information | 8 | 28 |
| Only changing the rest | 2 | 2 |
| Either change alone | 5 | 6 |
| Both changes required | 5 | 6 |

For **15/62**, the answer could switch with the clock writes fixed.
The 11 cases where both changes were required also show why testing
one part in isolation can miss a causal contribution.

Two comparisons after collection give context. In all 46 pairs,
swapping the earlier route letters also changed every head's output
at both minutes, although the reported time changed on only 15 pairs.
Changing only the question in the 16 historical comparisons changed
ten reported times with **no** change in those outputs or late keys.
And exchanging Knoll and Moss left all 16 natural answers unchanged
but changed five of the 16 replies with clock writes exchanged.
“Knoll” takes two tokens and “Moss” one. The second route name moves
one position, so this does not isolate the meaning of the destinations.

## The choice between numbers

The six attention blocks are 2, 5, 8, 10, 12 and 14, numbered from zero.
Each has 16 query heads. Each pair of query heads shares a key and a
value head. Each head has 64 coordinates. A query from the current
position scores each stored key by a dot product divided by eight.
The normalized weights combine the corresponding value vectors.

We selected a block and head by the mean change in required-number
margin on the first historical route order. The choices were **block 14
head 4** for hours and **block 14 head 15** for minutes. The [CPU
reconstruction](operands.c) matched all 4,096 saved output coordinates
bit for bit. It uses the actual half-precision dot product, running
normalization and rounded value accumulator. A separate [crossed
calculation](decompose.py) paired the two questions' queries with both
assignments of the same two numbers. All 16 interactions favored the
requested assignment: changing the labels changed the first-minus-second
numeral score more in K's favor when asking for K than when asking for M.

| Observation | Hours | Minutes |
|---|---:|---:|
| Higher numeral score on the required number | 26/32 | 27/32 |
| Model returned the right time | 26/32 | 26/32 |
| Changed requested bus moved preference in the expected direction | 26/32 | 26/32 |
| Best two-key layer subset, complete pairs | 2/10 | 3/10 |

On two correct answers the chosen head preferred the wrong number. On
three wrong answers it preferred the right one. Substituting just the
two numeral keys of the selected head on the decision step moved the
model's two-token margin toward the other required number in **64/64**
directions. It reproduced 10/40 eligible suffixes and **0/20** complete
pairs. [Intervening during prompt processing](PATHS.md) on those numeral
keys in all 64 layer subsets also fell short. Changing keys and values
from the first timetable name through prompt end transferred all 20
changed pairs without disrupting the other 12. That larger intervention
includes the question.

## Interference from the route record

Swapping just the route labels or reversing both complete route clauses
corrected the original 12 errors and turned 12 correct replies into
errors. Swapping only destinations changed no correctness grades.
Across the 64 directions, the [offline product calculation](ordinal.py)
held either the original query or the original pair of numeral keys
fixed. The counts below measure shifts **toward the time at the requested
bus's position in the new route list**, regardless of the timetable.

| Route edit | Keys alone | Query alone | Both | Model choice margin |
|---|---:|---:|---:|---:|
| Bus letters | 32 | 48 | 64 | 64 |
| Whole clauses | 32 | 49 | 64 | 64 |
| Destinations | 34 | 31 | 32 | 32 |

These are binary64 calculations on the stored operands. The [cache
experiment](ROUTES.md) intervened in actual computation during prompt
processing. With the timetable cache fixed, exchanging the route cache
transferred 16/24 changed directions and disrupted 14/40 unchanged ones.
The reverse gave 8/24 and 14/40. Exchanging both reproduced all 64
answers and both recorded choice scores exactly. Exchanging just the
route cache **with the timetable allowed to recompute** transferred all
24 and disrupted one unchanged direction. The two recorded logits
matched the donor exactly on 0/64 cases. Route keys alone gave 24 and three disruptions;
route values alone gave zero transfers.

### What crosses the end of the route list?

In the [boundary experiment](BOUNDARY.md), the two prompts in each
pair differ only at the route letters. From position 66 on they are
identical. The six attention blocks can read keys and values from
positions 0–65. Each of ten short convolutions can reach positions
64 and 65. We fixed all 22 sets of stored data to one endpoint or
the other, recomputing the timetable, question and entire reply.

Each entry below counts **full transfers / bidirectional pairs /
changed invariant answers**. There were 24 changed directions and 40
invariants on the original set, 38 and 62 on the later set. The latter
38 included 32 time changes and six changes only to the opening `Bus`.
Changing a correct answer to match an incorrect donor counts as transfer.

| Data taken from the other route order | Original 64 | Later 100 |
|---|---:|---:|
| All keys | 24 / 12 / 3 | 36 / 17 / 4 |
| All values | 0 / 0 / 3 | 1 / 0 / 4 |
| Keys and values | 24 / 12 / 0 | 38 / 19 / 1 |
| Convolution history | 0 / 0 / 0 | 0 / 0 / 1 |
| Keys and convolution history | 24 / 12 / 3 | 35 / 16 / 4 |
| Values and convolution history | 0 / 0 / 3 | 0 / 0 / 4 |
| All 22 sets | 24 / 12 / 0 | 38 / 19 / 0 |
| Keys and values, convolution history left to recompute | 24 / 12 / 1 | 35 / 16 / 0 |
| Block 5 keys and values alone | 18 / 6 / 0 | 25 / 8 / 6 |
| Everything except block 5 keys and values | 6 / 0 / 0 | 9 / 2 / 6 |

Fixing all 22 sets reproduced **41,943,040** original and **64,815,104**
later vocabulary scores, every sample through EOG. None of the other
exchanges reproduced every score for even one direction. The margin
moved toward the clock occupying the new route position in 64/64 and
94/94 directions with unchanged prefixes. The other six prefixes
changed before the decision. With only keys and values exchanged,
the one new disruption was `Bus V leaves at 14:06.` becoming
`V leaves at 14:06.` The earlier unconstrained experiment's one old
disruption changed the **time**, from 16:57 to 16:03.

At block 5, compare each timetable letter's query and the requested
letter's query with the two route keys. Query head 2 favored the same
letter **64, 64 and 64** times in the original set and **100, 95 and
100** times in the later set. Head 3, which reads the very same keys,
gave 16, 32 and 32, then 55, 50 and 50. These are binary64 products
on saved operands. Exchanging only the shared keys of heads 2 and 3
transferred 9/24 and 18/38 changed answers, disrupting three and eight
invariants. Exchanging all other block 5 keys together transferred
0/24 and 3/38. Recognizing a name is only one part of the interference.

### Which head reads the name?

The route list supplies one key per position to two different queries.
To separate **name** from **position**, we held a route position and a
later query position fixed. We compared four products: the query for
each of the two names against the key for each of the two names. If
the two matched products sum to more than the two mismatched products,
the score favors matching identities after canceling fixed preferences
for either name. Each product uses the recorded vectors, half-precision
conversion and the CPU's reduction order. The [offline calculation](name_scores.py)
first reproduced all 7,616 scores of the earlier block 14 controls.

| Query position | Original: head 2 | Original: head 3 | Later: head 2 | Later: head 3 |
|---|---:|---:|---:|---:|
| First timetable name | 64/64 | 0/64 | 100/100 | 10/100 |
| Second timetable name | 64/64 | 0/64 | 100/100 | 21/100 |
| Question name | 64/64 | 0/64 | No matched edit | No matched edit |

Head 2 favored matching in **392/392** comparisons. Head 3 favored
matching in **31/392**, with no ties. These are comparisons within
the same 164 prompts. Only the original set varies the requested
bus alone. A local preference between two positions says nothing
about the weight on a third position, or what later layers will do.

The [receiver experiment](RECEIVERS.md) changes which queries see
the altered keys in the actual network. Its reference is the **single
shared key head exchange**, distinct from swapping the entire route
list. This exchange changed 13 original and 29 later answers; 10 and 24
respectively changed the clock. Other changes added or removed `Bus`.
For each partial exchange below, the two numbers are **changed answers
reproduced / previously unchanged answers disturbed**. The last column
counts correct replies on the later 100 against their original timetables.

| Reads using the altered route keys | Original: 13 changed, 51 unchanged | Later: 29 changed, 71 unchanged | Later correct |
|---|---:|---:|---:|
| None | 0 / 0 | 0 / 0 | 84 |
| Head 2 only | 11 / 0 | 25 / 3 | 62 |
| Head 3 only | 0 / 1 | 0 / 0 | 82 |
| Both heads, prompt only | 5 / 3 | 9 / 4 | 70 |
| Both heads, decoder only | 0 / 3 | 3 / 2 | 77 |
| Head 2 at the two timetable names | 1 / 5 | 5 / 18 | 60 |
| Head 2 at the question name | 4 / 1 | 4 / 1 | 80 |
| Head 2 at the generated subject | 0 / 3 | 2 / 1 | 79 |
| Both heads, just the two route name keys changed | 12 / 0 | 25 / 0 | 62 |
| Both heads, only other route keys changed | 1 / 0 | 1 / 0 | 84 |
| Both heads, all route keys changed | 13 / 0 | 29 / 0 | 64 |

A zero in the disruption column protects the invariant subset only.
For example, head 3 alone still spoiled two of the later answers on
which the reference exchange changed the reply. The full exchange
fixed two mistakes and introduced 22 on that panel. None of the
partial exchanges reproduced every vocabulary score on any direction.

The two heads were reconstructed before each partial decoder edit:
**58,972** native head outputs, **3,774,208** coordinates, bit for bit.
The decoder used its own actual preceding tokens each time. For eight
original and twelve later changes, *both* the prompt-only and
decoder-only exchanges gave exactly the unaltered reply. On case 23
the model correctly put M at 16:03. Its margin over 17:03 was
`7.227136611938477`. Changing only the prompt reads gave
`4.16530704498291`; changing only decoder reads gave `4.531232833862305`.
Adding those changes predicts `+1.4694032669067383`. Changing both gave
`−1.729888916015625` and the wrong time. Where all four prefixes agreed,
this addition gave the wrong sign on 6/61 original and 10/93 later
decisions. The effect depends on what the later computation receives.

### Which reads must change together?

We [tested every combination](INTERACTIONS.md) of four groups: head 2
reading the timetable names, the question name, the generated subject,
and all remaining reads by the two heads. The first three together
reproduced 12/13 and 25/29 changed replies, disturbing zero and four
unchanged replies. The remaining group alone disturbed one original
reply and reproduced one of the later changes. Neither simplifying
assumption in the protocol held.

| Fewest groups that reproduced the changed answer | Original /13 | Later /29 |
|---|---:|---:|
| One | 5 | 11 |
| Two | 7 | 11 |
| Three | 1 | 6 |
| All four | 0 | 1 |

On case 118 the route list named F then H. The schedule gave H at
11:15 and F at 11:49. The natural answer put H at 11:49. Only the
full exchange gave “Bus H leaves at 11:15.” Conversely, in eight cases
adding another group to an already successful combination lost that
match. A match here can also be a mistake.

For 61 original and 87 later questions, all 16 runs reached the choice
with identical preceding tokens. We calculated each combination's
contribution after subtracting the contributions of its strict subsets,
using the exact recorded binary numbers. Adding just the individual
effects to the original margin predicted the wrong sign on 9 and 17
questions. Including all pair effects still missed four and five.
Including the triples missed one later choice: case 136. The margin
for 11:15 over 11:49 was `+0.03419208526611328` through order three;
the measured full change gave `−0.2182331085205078`. It assigned P
the wrong time. The expansion describes the measured output after
recomputation. It does not locate where the interactions arose.

## The bus letter the model just wrote

All 64 original answers began `Bus` and the requested letter. The
[feedback experiment](ECHO.md) kept the visible sample intact and
independently varied the saved question state and the letter fed back
to the decoder. On the 40 directions where both natural questions
yielded different correct clocks:

* Changing only feedback switched the first time 40 times. Only 23
  complete suffixes matched. The other 17 continued past the first time.
* Changing only the question state switched zero complete suffixes.
* Changing both reproduced all 40. Neither isolated change preserved all
  24 naturally unchanged suffixes.

The following experiments compare the **two feedback endpoints for
each fixed question**, including the incorrect answers. The clock
differed for 24 hour questions and 22 minute questions. Testing both
directions gives 92 changed and 36 invariant directions. The suffix
starts after the letter. Invented feedback never earns accuracy credit.

| Attention outputs exchanged | Hour clocks /48 | Minute clocks /44 | Invariants damaged /36 | Same full suffix as opposite feedback /128 |
|---|---:|---:|---:|---:|
| All blocks, letter through choice | 48 | 43 | 0 | 111 |
| All blocks, before choice | 48 | 43 | 0 | 113 |
| All blocks, choice only | 47 | 44 | 0 | 98 |
| Selected block 14 head at choice | 8 | 14 | 0 | 54 |
| Block 8, before choice | 46 | 44 | 0 | 110 |
| Block 8, letter only | 43 | 34 | 2 | 103 |
| Block 8, other pre-choice steps | 4 | 8 | 2 | 46 |
| Block 8 head 12, before choice | 43 | 36 | 1 | 102 |
| Block 8 other heads, before choice | 1 | 4 | 3 | 38 |

The [full interval](READOUT.md) missed case 45 in one direction. Its
two choice logits were 20.233179092407227 and 20.2357177734375.
Decision-only substitution reversed their order, while missing another
case. The [block 8 tests](RELAY.md) found a strong effect at a particular
step and head; neither alone accounts for the result.

### What persists after the letter?

The next sample was ` leaves` in every control. As the decoder consumed
that word we [substituted stored state](STATE.md) for the previous
letter: the letter's key and value rows at six attention layers and its
most recent input at ten short convolutions. We made no further edits.

| Stored quantities exchanged | Changed clocks /92 | Damage /36 | Full suffix /128 | All vocabulary scores at every step /128 |
|---|---:|---:|---:|---:|
| Keys | 2 | 1 | 37 | 0 |
| Values | 89 | 2 | 110 | 0 |
| Both | 78 | 1 | 110 | 0 |
| Convolution inputs | 14 | 1 | 49 | 0 |
| Values and convolution inputs | 90 | 1 | 119 | 0 |
| All except the last convolution | 92 | 0 | 128 | 0 |
| All | 92 | 0 | 128 | 128 |

All 128 full exchanges matched **86,179,840 logits** across 1,315
positions, starting with the prediction after ` leaves` and ending
at EOG. Empty controls matched the original runs. Omitting just the
last convolution still reproduced the entire text and all 128 choice
distributions, yet changed earlier scores on every run. A three-tap
convolution in the last block has a direct two-position history. Once
the letter leaves that history and the emitted tokens agree, it has no
later block through which to affect a more distant position.

### Can we fix errors by pointing at the schedule?

At the letter step [head 12 of block 8](MENTIONS.md) scored the supplied
letter highest somewhere in the prompt on all 128 feedback runs. In the
64 natural runs the maximum was on the question 32 times, the schedule
12 times and the routes 20 times. Exchanging this one head on this
step switched 76/92 changed clocks and disrupted one invariant. Exchanging
only the scores and values at the two schedule letters switched 15 and
disrupted seven. Exchanging all five name mentions switched 69 and
disrupted two.

We then [forced that head's output](REDIRECT.md) to the value vector of
whichever timetable letter it scored higher, once, when consuming the
generated bus letter. The code saw no target clock. The 564 prompts
were all exposed; the control had to reproduce each full prior sample.

| Prompts | Preferred the requested timetable letter | Natural correct | Forced correct | Fixed | Lost | Forced pairs |
|---|---:|---:|---:|---:|---:|---:|
| Original 64 | 64 | 52 | 58 | 6 | 0 | 26/32 |
| First new 100 | 98 | 84 | 81 | 1 | 4 | 31/50 |
| Routes first, requested bus first | 100 | 98 | 96 | 0 | 2 | 46/50 |
| Routes first, requested bus second | 100 | 64 | 74 | 14 | 4 | 24/50 |
| Routes after the timetable | 59 | 52 | 54 | 4 | 2 | 4/50 |
| Timetable alone | 64 | 98 | 51 | 0 | 47 | 4/50 |

Without routes the model answered 34 questions correctly even though
the head preferred the wrong label. On 30 forced runs across all sets
the response left the accepted sentence forms. One began with two real
departures and concluded “Therefore, F leaves bus H at 04:48.”
**No redirection is used in chat.** The results separate recognition
of the subject, association with the value and delivery of an entire
correct answer. They leave open how those computations generalize to
other wording, corrections and longer lists.

## Why the two CPUs chose different words

On [mixed question 90](../transfer/answers.jsonl#L91), the first three
samples were `The red ribbon`. The M4 continued ` is` and the Motorola
` measures`. These words were the two highest scoring of 65,536.
The score for ` is` minus ` measures` was `+0.10421180725097656` on
the M4 and `−0.0044612884521484375` on the phone. Both drafts gave the
right length. Strict delivery and the saved turn agreed on `9 metres`.

The [residual experiment](RIBBON.md) found the first differing sum
after attention in block 5. All 892 unequal coordinates were in one
row, **position 71, the newline following the blue-ribbon sentence**.
The next two convolutions spread the difference through positions 73
and 75, respectively. Block 8 spread it through the last prompt token
at 111. On each of the three subsequent decoder calls the first
differing sum was in block 8. Exchanging the sums at one boundary
throughout those four calls transferred all four distributions and the
entire reply from block 5 attention onward, in both directions.

The [arithmetic experiment](ROUNDING.md) then isolated a single
coordinate **during the prompt alone**. Both devices used identical
inputs to the position-dependent rotations in blocks 2 and 5. Of
3,584 angles, all agreed. The trigonometric results differed at 16
cosines and 26 sines. One stored half-precision key differed at block 2;
no eight-bit output code or residual sum differed there. At block 5
exactly one of 114,688 half-precision query coordinates differed.

| Row 71, block 5, query head 13 | M4 | Motorola |
|---|---:|---:|
| Sine of `0.16836756467819214` | 0.1675732135772705 | 0.1675732284784317 |
| Rotated coordinate 14 | 0.6291504502296448 | 0.629150390625 |
| Converted to half precision | 0.62939453125 | 0.62890625 |
| Attention output coordinate 25 | 0.026556652039289474 | 0.02655721828341484 |
| Scaled for eight-bit comparison | 116.49940490722656 | 116.50228881835938 |
| Integer code | 116 | 117 |

The sine values are adjacent binary32 numbers. [Rational bounds on
the sine series](numerics.py) place the mathematical value nearer
the M4 result. The phone's rotated query was **exactly halfway**
between the two half-precision values, so ties-to-even selected the
lower one. The M4 result was one binary32 step above the midpoint.
The scores changed at prompt positions 18, 29, 35, 44, 49 and 69.
Reconstructing the tiled calculation matched every output coordinate
of all 16 heads at row 71 in both blocks on both machines.

Only one byte differed across the separately computed block 5
eight-bit representations. We tested all 32 unequal output coordinates
in that group individually in the native graph. Only coordinate 25 of
head 13 (857 across heads) transferred the other result. Exchanging
just the differing query coordinate also sufficed. Each intervention
reproduced **all 262,144 scores across the first four samples and the
complete other reply** on both machines. The native projection can
pack its inputs differently from the comparison encoder. The tests
changed its actual floating-point inputs. This explains the wording
change for this request; it gives no correctness rule or explanation
for a different prompt.

### Which other replies change with the rotation table?

We [replayed ten previously divergent prompts](TABLES.md) with the
current CPU builds. The ordinary runs reproduced **20/20** original
token sequences through EOG. For each position the CPU uses a sine
and a cosine to rotate pairs of coordinates in the attention queries
and keys. We exchanged only those function tables. Each machine
calculated the vectors itself, including each new decoder input.

Across 3,072 positions and 32 pairs per position, all 98,304 angles
agreed. The tables differed at 773 cosines and 1,108 sines, each by
one binary32 step. Reconstructing the native rotations before each
edit matched all 83,155,968 coordinates across both directions and
conditions. On the M4, 138,006 rotated coordinates changed, 73 after
conversion to binary16. On the Motorola the counts were 132,254 and 74.

| Prompt | First differing sample | Directions matching all 65,536 scores there | Directions matching the entire other reply |
|---|---:|---:|---:|
| Repeated names 27, 118, 135 | 1 | 6/6 | 6/6 |
| Study 24, case 132 | 1 | 2/2 | 2/2 |
| Trial 1, case 50 | 10 | 2/2 | 2/2 |
| Trial 2, case 55 | 13 | 0/2 | 0/2 |
| Trial 2, case 69 | 38 | 2/2 | 2/2 |
| Trial 2, case 71 | 4 | 2/2 | 2/2 |
| Ribbon 90 | 4 | 2/2 | 2/2 |
| Photosynthesis | 55 | 2/2 | 1/2 |

On the boat question (55), each CPU kept its own scores and entire
draft. Both added 11 and 5 and reported 16, an unsupported total.
On the science question, the phone using M4 rotations reproduced all
793 M4 samples. The M4 using Motorola rotations followed the phone
through sample 129. At 130 it chose 968 instead of 810, and stopped
at 815 samples instead of 886. All lengths include EOG.

### What still differs at identical rotations?

Attention computes a weighted average of available values. It tracks
the largest score seen so far and rescales the sum when that maximum
increases. The [next experiment](EXPONENTS.md) held the **Motorola
rotation table fixed on both systems**. It substituted the other CPU's
scalar exponential only at the exact binary32 argument being evaluated
by the receiving machine. The vector softmax stayed local.

Across the two prompts the CPUs called the scalar function on 500,444
distinct shared arguments. For 3,171 inputs the two outputs differed,
each by one binary32 step. None of the substituted factors differed
after conversion to binary16. The running denominator still uses
binary32. The four crossed runs changed 1,165 and 1,286 attention
output coordinates for the boats and 4,453 and 4,396 for the science
reply. Each reconstructed native output matched exactly. All arguments
were present and all four exchanged event sequences matched the donor.

Changing the scalar function through the decision reproduced every
vocabulary score at sample 13 for the boats and 130 for the science
question in both directions. Both boat replies transferred completely.
The M4 reproduced all 886 Motorola samples. The Motorola, returning to
its own scalar function after sample 130, matched the 815-sample
endpoint through sample 415, then selected 916 instead of 730 and
finished at 864.

### Following the science answer through EOG

We [kept the same rotations and extended the scalar exchange](TAIL.md)
through the entire reply. At a padded key length of 512 the CPU begins
splitting the work between two threads within each head. We reconstructed
both partial sums and tested nine rounding orders for combining their
numerators and denominators. On both machines exactly one survived:
round the second product, then fuse the first product with the addition
for both sums. No two surviving orders ever disagreed on an edit.

| With the Motorola rotations fixed | M4 result | Motorola result |
|---|---:|---:|
| Samples through EOG | 815 | 886 |
| Scalar function calls | 38,429,325 | 44,802,285 |
| Distinct arguments | 1,614,545 | 1,692,100 |
| Sample 416: score of 730 minus score of 916 | +0.00745391845703125 | −0.2738075256347656 |

Both directions reproduced the **entire other answer** and all
196,608 vocabulary scores at samples 55, 130 and 416. All 22,867,968
native attention coordinates matched the independent calculation
before substitution. No argument was missing. The frequency and
first-use order of every distinct argument matched the other run.
We did not save every intermediate score or every repeated call's
position in this longer test.

Together the experiments explain how the two original wordings
could arise. With the Motorola rotations the M4 switched from its
original 793 samples to 815. Adding the Motorola exponential results
gave the original 886 Motorola samples. The reverse rotation exchange
alone already gave the 793-sample M4 answer on the phone. These are
sufficient changes on these prompts. They do not tell us which answer
is factually better.

[Replay and source identities](REPRODUCE.md) · [Independent source reader](../transfer/README.md)
