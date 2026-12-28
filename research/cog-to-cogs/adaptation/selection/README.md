# Can the model tell which bus owns a time?

[Protocol](PROTOCOL.md) · [Full tables](RESULTS.md) · [Reproduce](REPRODUCE.md) ·
[Observation ledger](records/records.sha256)

**Yes, the edit improved fact selection on familiar wording. We could
not establish that the improvement transferred.** When a bus moved
to a different time, the edited model picked both times correctly on
a median 121 of 144 pairs in prose, up from 83. On a new departure-board
format it went from 117 to 121. Two of five runs got worse there. The
edit also made the model far more likely to supply a time when the
evidence was missing or contradictory.

**Decision: keep the model frozen.** Presenting the same information
as a departure board and rewording the request raised correct replies
from 18/288 to 205/288 without training. The edit raised that second
count to a median 229, at a [cost to other tasks](#what-it-cost).
We also tested [scoring the three buses together](#how-scoring-the-buses-together-helps).
That calculation assumes a distinct time for each bus.

## What the unedited model can already do

We gave LFM2.5-350M the same three departure times and asked about each
bus. Then we moved the bus numbers to different lines, leaving every
time in place, and asked again. A pair counts only if the answer is
correct **both before and after** the move. Each column uses the same
48 fresh timetables, 144 pairs and 288 questions.

| How we obtained the answer | Prose: turns | Prose: pairs | Departure board: turns | Departure board: pairs |
|---|---:|---:|---:|---:|
| Model writes the answer freely | 18/288 | 2/144 | 205/288 | 71/144 |
| Pick the highest-scoring listed time for each question | 220/288 | 83/144 | 258/288 | 117/144 |
| Match all three buses to the three times together | 288/288 | 144/144 | 282/288 | 138/144 |

Only the first row is a normal reply. The second uses each time printed
in the input as a possible complete answer. We measure how likely the
model is to write that exact hour, colon, minutes and stop token. The
third uses an additional fact we know about these synthetic timetables:
each time belongs to exactly one bus.

On the new format, **half the timetables used three times in the same
hour**. Free answers passed 38 of those 72 pairs. Ranking passed 68
and joint matching passed all 72. A rule that always chose the first
or last time got one third of individual turns right and zero pairs.
Assigning the times to the questions in order also got zero pairs.

### The same passenger question, twice

In prose, the model replied `23` to this question:

> Bus 478 leaves at 11:15. Bus 300 leaves at 11:37. Bus 504 leaves at
> 11:49. When does bus 300 leave? Answer only HH:MM.

Here it replied `11:37`:

```text
Departure board:
11:15 | Route 478
11:37 | Route 300
11:49 | Route 504
At what time does route 300 depart? Respond with the time alone in HH:MM format.
```

After moving route 300 to the last line, the replies were `23` and
`11:49`. All three buses left during the same hour. The model followed
the minutes in the second format. These are rows 78 and 81.

Across all 288 questions, the change in presentation **fixed 190
answers and broke three**. That is a gain of 64.93 percentage points
(paired 95% interval 59.38 to 70.49). The table, word order, header,
question and instructions changed together. We cannot attribute the gain
to any one of them. Both formats were fixed before testing. This held-out
format differs from the rewrites in the [earlier diagnosis](../diagnosis/README.md).

The scores explain why ranking and writing differ so much. On the
prose requests, the median probability assigned to the three listed
times **combined**, each followed immediately by a stop, was 0.99%.
On the departure boards it was 84.39%. A time can lead the other two
and still lose to a reply outside the list. In prose the model stopped
after two digits 185 times and wrote 79 times absent from the board;
54 of those ended in `:00`. On the departure board these counts fell
to 42, 21 and 11. Every reply in both formats reached a stop token.

### How scoring the buses together helps

On one prose timetable all three questions ranked `08:30` first.
Here are the frozen model's log probabilities for each complete time;
a less negative value means more likely. Bold marks the best
one-to-one assignment (rows 42–44).

| Bus asked about | 08:42 | 08:30 | 08:12 |
|---|---:|---:|---:|
| 843 | −12.08 | −4.27 | **−5.02** |
| 326 | −12.60 | **−2.41** | −9.29 |
| 306 | **−5.37** | −3.87 | −7.37 |

Bus 326 has the strongest preference for `08:30` over its alternatives.
Assigning it that time lets the other two take their second choices.
All three are correct. More generally, we add the three scores for
each of the six possible assignments and choose the highest sum. A
preference for a particular time that is common to all three questions
cancels: every assignment uses it once. The calculation sees only these
nine scores for one display. It cannot see the answer key or what
happened on the other version of the board.

The perfect prose result has limits. Even on the training boards the
unedited model missed one of 64 full displays. On the held-out format,
matching repaired 26 independent picks and broke two. For example, both
714 and 329 preferred `07:42` in rows 72–74. The matcher gave that
time to 714 and moved 329 to `01:15`, reversing their actual departures.
After moving intact lines, only 131/144 questions were correct both
before and after reordering. A literal parser for these exact grammars
passes all 1,200 references, including the controls.

This method needs three queries and nine scored continuations. It
assumes every bus is present, with one distinct time each. On a real
schedule two buses can share a departure. A service can also be absent,
or two notices can disagree. Forcing a match under those conditions
could invent an answer.

## What we trained

The training set had 32 other timetables, each queried six times in
prose. The 96 bus numbers and 96 full times were disjoint from the test
boards. All four edits saw the same examples in the same order for
each of five seeds. Each used 16 coefficients in the
[previously fixed directions](../fields/PROTOCOL.md), one pass and
the same final weight change norm. We kept the base weights frozen.

* **Reference** rewards the probability of writing the correct answer,
  including the stop token.
* **Select** rewards the correct answer's share of the probability
  assigned to the three complete times. This was the primary test.
* **Shuffled** uses the same comparison with randomly reassigned
  training answers. Each position still wins once per display.
* **Protected** uses the correct comparisons in directions chosen to
  reduce interference with intent and JSON.

For example, suppose the correct time gets 0.8% probability and the
two wrong times get 0.1% each. Its share is 80%. Multiplying all three
probabilities by ten leaves that share at 80%, even though the chance
of writing a listed time has grown from 1% to 10%. This is why we
measured selection and free replies separately. We also checked
fallback behavior and unrelated tasks without training on them.

## What changed after training

Medians over five runs. The first two numeric columns require the model to
rank the right time first on **both** versions of the question. The
other two count complete replies it wrote freely, one question at a time.

| Training | Prose pairs /144 | Board pairs /144 | Prose replies /288 | Board replies /288 |
|---|---:|---:|---:|---:|
| Frozen | 83 | 117 | 18 | 205 |
| Reference | 122 | 93 | 214 | 213 |
| Select | 121 | 121 | 180 | 229 |
| Shuffled | 73 | 88 | 75 | 192 |
| Protected | 97 | 118 | 34 | 213 |

**Familiar wording.** Selection training gained 26.39 percentage
points on pairs (paired 95% interval +15.97 to +36.11). Every run
improved, including on new times during the same hour. The reference
edit reached 122 pairs and wrote more correct answers. This experiment
gives no reason to credit the familiar gain uniquely to training
against wrong alternatives.

One clue connects this to the [earlier minute errors](../diagnosis/README.md#what-the-edit-changed).
In 144 prose questions exactly one listed time ended in `:00` or `:30`.
It was correct on 48. The frozen model picked that time 79 times,
including 34 mistakes. Selection training reduced those counts to
medians of 55 picks and 10 mistakes. In the departure-board format
the frozen model already made only four such mistakes.

**New format, primary test.** The five selection fits scored 100,
121, 123, 99 and 130 pairs. The median change was **+2.78 points**
(95% interval −16.67 to +9.72). We required at least five points
and a lower bound above zero. Comparing with the reference edit
alone would be misleading: selection beat it by a paired median
18.75 points, but the reference edit itself lost 24 pairs against
frozen at the median. The protected edit gained just one pair at the
median and showed no median gain when the three hours matched.

**Writing the answer.** Correct board replies rose in all five runs,
from 205 to 212–265. The median was 229 (+8.33 points; 95% interval
−0.35 to +21.18). Both replies were correct on 90/144 pairs, up from
71. Across the five runs, 142 of 178 newly correct replies were on
questions where the frozen model already ranked the right time first.
The edit also broke 50 previously correct replies. These counts reuse
the same questions. The [breakdown](RESULTS.md#which-answers-changed)
also shows how uneven selection was: pooling the five runs gives 37
newly correct pairs and 49 lost pairs, even though the median run
gained four. The two bad runs lost more than the three good runs gained.

## What it cost

The original fallback instructions were tested separately, on prose.
On clear cases the selection edit recovered a median 14/48 times.
On missing cases every fit still scored 0/48. With conflicting reports
the correct response was `CONFLICT`.

| Measure | Frozen | Select | Protected |
|---|---:|---:|---:|
| Correct conflict responses /48 | 45 | 7 | 35 |
| Unsupported times on missing or conflicting evidence /96 | 3 | 40 | 9 |
| Previously correct intent answers broken /48 | 0 | 12 | 1 |
| Previously correct gate answers broken /48 | 0 | 6 | 0 |
| Previously correct number comparisons broken /48 | 0 | 1 | 0 |

New errors count separately from repairs. The best selection run for
board pairs (130/144) also gave 75 unsupported times and recognized
zero conflicts. No run was selected for use. The shuffled control
also had a severe failure: seed 317 got zero of 1,008 free replies
right and 905 ran out of tokens. We kept it in all summaries.

## Scope and checks

This was an exploratory BF16 experiment on LFM2.5-350M on an M4.
The paired intervals resample the 48 numerical boards and five seed
indices, keeping the related questions together. They do not cover
other tasks, natural timetables or the production handset model.
The experiment identifies a format-sensitive behavior. It does not
locate a neural circuit or establish an independently editable skill.

The [frozen manifest](freeze.jsonl) binds all 1,200 prompts, update
orders, labels and the live collector. All 20 fits replayed exactly,
including step hashes. The five zero controls reproduced the standalone
baseline. We archived 26,208 replies and 71,136 candidate sequences
including repeated controls. A separate calculation without hooks or
padding reproduced all 2,736 frozen candidate scores through the stop
token. We retained no experimental weights.
