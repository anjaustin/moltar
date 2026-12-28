# Cog to Cogs: what can Moltar reliably answer?

**Moltar can quote the right rule and still give the wrong answer.** We want a more dependable assistant on the same phone, with the same 350M model. The approach we’re testing is to let the model handle language and give specialized components responsibility for calculations, comparisons and factual checks. Each “cog” has a specific job, a way to check its work and a reason to decline when the evidence falls short.

**Which departure is current?** [Default chat](research/cog-to-cogs/departures/README.md) now handles 24 ways to describe a change. On 72 host requests the original model's final printed time matched the target 22 times. The native reader delivered the requested time on all 72. It can also withhold useful answers when a notice repeats a change or adds a condition.

**Does a correct prompt guarantee a complete reply?** With [count notes](research/cog-to-cogs/reliability/README.md) enabled by default, the Motorola and M4 answered all 44 development counts and 11 of 12 separate count controls correctly. In the remaining case the note named both conflicting voltages but the model returned only “3.7V”. Name notes remain opt-in because two previously correct replies lost the current name on the M4.

**Can Moltar read once and answer later?** The standalone [Semantic Memory experiment](research/cog-to-cogs/semantic/README.md) saves each event with its source and revision. After a restart it can answer several questions and replace a reading when the evidence changes. On one fresh report, it counted each play twice because the article repeated it in a scoring table. The longest kick stayed correct while the count and total doubled. The experiment stays separate from chat.

**Where does meaning get lost?** In [150 controlled pairs](research/cog-to-cogs/semantic/identity/README.md), two stories that required different answers produced identical facts. An experimental reader recovered the distinction in all 50 pairs with explicit play IDs. It still treated “same play” and “next play” alike. On 26 additional single-game reports selected for their abbreviations, it answered all seven questions correctly on nine and declined the rest.

**Does a conclusion still apply?** The [next experiment](research/cog-to-cogs/semantic/context/README.md) saved the evidence behind each answer. After an earthquake in a fictional bridge register, the old inspection still counted as a pass, while current clearance required reinspection. All 1,784 controlled reviews matched fresh decisions on the Motorola and M4. The new grammar distinguished “same play” from “next play” in explicit logs. It could not establish coverage from ordinary game articles.

**Can a fresh answer confirm a saved one?** In the [red-team test](research/cog-to-cogs/semantic/redteam/README.md), 400 of 800 reviews through the older game importer approved an unsupported answer. Asking again agreed with every error. Both paths depended on the same reading of the evidence. In one report, the importer overlooked a real score and counted a void kick. The count was right and the citations were wrong.

**Recorded chat trials:** On both the Motorola and M4, [strict verification](research/cog-to-cogs/transfer/README.md) answered all 100 historical mixed questions and 100 questions about movement stories. Both sides of all 50 pairs passed in each panel. The mixed questions were used during development. The story test used 50 separately reserved bAbI questions and 50 changes. With human-written questions about Wikipedia paragraphs, the checker declined all 5,928 answerable requests. Ordinary chat still generates its own replies. Verification remains opt-in.

**Current reader:** On both the Motorola and M4, [strict delivery](research/cog-to-cogs/transfer/README.md#current-delivery-checks) matched all 100 historical answers on each of the first two panels and the movement stories. It matched 99/100 mixed answers. In [case 86](research/cog-to-cogs/transfer/answers.jsonl#L87) the question asks about the road to Vale. One source says “it reopened” and the other mentions yesterday’s closure. Neither names the road. The reader now declines to confirm it is open. In a separate test a bulletin naming Vale established `yes` for Vale. The reader cited only that bulletin and declined to use it to answer the same question about Oslo.

**Does the model follow changed evidence?** In a [recount of the four archived panels](research/cog-to-cogs/README.md#when-the-evidence-changes), all 400 drafts per device reached the end token. Only 172 passed whole-answer review. In 176 pairs, changing the evidence changed the required answer to the same question. Both drafts passed in 47 pairs. Another 47 pairs produced identical drafts. This makes paired accuracy before verification a useful test of model adaptation.

**What happens to a correct draft?** The expanded checker recovered 11 of 12 answers the first two trials withheld. The twelfth was “The capital of Portugal is Lisbon.” There was no document and no saved evidence. Strict mode still asked for more information. With a [source](research/cog-to-cogs/transfer/README.md#the-twelve-correct-drafts-previously-withheld) supplied, it delivered Lisbon. On a separate 120-question mixture, [releasing all 87 deferred drafts](research/cog-to-cogs/transfer/README.md#would-returning-the-original-draft-recover-the-last-answer) would recover 38 supported replies and deliver 48 unsupported ones and one omission.

**First engineering trial:** [source verification](research/cog-to-cogs/verification/README.md) raised complete answers from 53 to 100 on the Motorola for 100 questions written for its grammar. The reader alone also got 100. The trial-1 reader declined all 16 additional challenges, including eight correct drafts; later reader revisions changed 13 of those 16 decisions ([live check](research/cog-to-cogs/verification/README.md#live-reader-check)). On the historical mixed workload the reader covered only 26 of 100 questions. Declining the other 74 would withhold 31 correct model answers. `--verify shadow` shows the proposed decision. `--verify strict` waits for the model to finish, then delivers a checked answer, a qualification or a refusal.

**Second engineering trial:** with [six kiln documents](research/cog-to-cogs/coverage/README.md) in the index, the first checker had declined all 16 questions about cabin assignments. The new checker could exclude the temperature readings and use the user's statement. It got all 16 right on the Motorola, including three the model missed. Across the second 100-case panel the model passed 13/50 pairs and strict delivery passed 50/50. Four correct drafts were withheld on 16 separate challenges.

Passing both panels still left errors. For example, suppose a lake has one fish in total, some red fish and some large fish. The two groups do not overlap. The second checker could repeat the total of one. [Testing every assignment of eight objects](research/cog-to-cogs/coverage/limits/README.md) exposed the missed contradiction and six missed deductions. The revised checker now reports the conflict. When the total changes to two, it can establish that one fish is red.

**Frozen LFM2 and CoQA:** On the 500 first CoQA questions, choosing between trained reader answers with LFM2's complete draft raised exact matches from 117 to 131; [phrase selection](research/cog-to-cogs/lfm2/README.md) reached 189 and a [red-team recount](research/cog-to-cogs/lfm2/redteam/README.md) reproduced it from raw records. A separate SQuAD-Adversarial test answered both versions correctly on 189/787 pairs, up from 137. The CoQA panels had been exposed during development, so these are development comparisons rather than held-out estimates. Raw third-party text and drafts are not redistributed; the repository keeps aggregate records and hashes, and the local recordings remain under `build/`.

## A rule the model could repeat

Here is an [actual exchange](research/cog-to-cogs/bedrock/observed/questions.jsonl#L43) with both facts in the prompt:

> **Reference:** The tour is given in Welsh on even dates and English on odd dates.
>
> **Reference:** Today is 15 June.
>
> **Question:** Which language is today's tour in?
>
> **Moltar:** The tour is in Welsh on even dates and English on odd dates. Today's tour is in Welsh.

The answer should be **English**. Asked separately, Moltar reported the date correctly and called it odd whichever option we listed first. Asked directly for the odd-date language, it said Welsh. Those questions show which facts we can elicit separately. They leave open how the model reached its combined answer.

Across [all 30 June dates and four versions of the rule](research/cog-to-cogs/june/README.md#complete-answers-with-no-supplied-history), Moltar chose the first listed language 120 times. That gave it 60 correct answers. When we exchanged which language went with which dates while keeping the first name in place, **zero of 60 pairs** were right both times. A traveler needs the answer to change when the schedule changes.

## Where a small component helped

Consider the [clinic’s chairs](research/cog-to-cogs/remedy.jsonl#L72). There are 11 padded chairs and 25 green chairs. The two groups cover all the chairs, and five chairs belong to both groups. The question asks for the padded count and the total.

* The model said there were 36 chairs, then corrected itself to 31. An early check would have stopped at 36.
* The experimental count solver used the overlap and coverage statements to calculate `11 + 25 − 5 = 31`. It returned all the requested information: “The Clinic has 31 chairs in total. The Clinic has 11 padded chairs.”
* The solver needs evidence for those assumptions. If the groups might overlap by an unknown amount, the two counts alone cannot establish a total. The padded count can still be reported.

On [100 questions written in a controlled form](research/cog-to-cogs/REMEDY_RESULTS.md#frozen-comparison), the model gave 27 fully supported answers. The review counted an incorrect assertion as a failure even if the model corrected it later. Checking and repairing completed drafts yielded 100 passes. **The solver alone also got 100.** The extra correct answers came from the solver. Even with hindsight, choosing the best recorded stopping point could yield only 33 passes in total.

### The cost of answering outside the rules

We then tried [100 new questions](research/cog-to-cogs/NATURAL_RESULTS.md#transfer-whose-answer-was-right). The solver recognized 12 of the 20 count questions. It declined the other eight and all 80 questions outside its specialty. Here is what each decision would mean for a user:

| What the user receives | Correct | Wrong | Withheld |
|---|---:|---:|---:|
| The model’s complete answer every time | 46 | 54 | 0 |
| Only answers the original solver can establish | 12 | 0 | 88 |
| Checked answers where possible, otherwise the model’s draft | 51 | 49 | 0 |

The fallback supplied **39 useful answers and 49 errors**. Withholding every fallback would also lose those 39 successes. The right balance remains open. A component declining to check an answer tells us about its own limits. It says nothing by itself about the truth of the draft.

An explicit statement of uncertainty can be a complete answer. In the [Loom example](research/cog-to-cogs/MANIFOLD_RESULTS.md#the-counterexample), the old fee expired and a proposed replacement was never approved. Asked for the current fee, Moltar quoted the proposal as current, even when we reversed the passages. A check that relied on agreement and a matching source accepted that error. A supported answer would be: **“The current fee is unknown. The $26 proposal was never approved.”**

## What the model’s scores reveal

Before it chooses a word, the model scores possible continuations. On [6 and 7 July](research/cog-to-cogs/july/README.md), it called both dates odd. Yet “even” came closer to winning on the 6th. An external program knew that exactly one of these two days had to be even. Comparing the scores let it assign “even” to the 6th and “odd” to the 7th.

That comparison worked on 125 of 128 July pairs. Two replies used unexpected wording, leaving three overlapping pairs without a decision. The model’s own tour answers were correct on 64 of the 128 original questions. A separate program that read the date and applied the written rule directly answered all 128 without calling the model. Each result measures a different procedure.

The [bus test](research/cog-to-cogs/orientation/README.md#a-change-in-passage-order-reverses-the-result) exposed the risk. Bus K left at 09:15. Moving M from 09:05 to 09:25 made K the earlier bus. In one example, K’s relative score fell just when K became correct. Reversing the order of the two passages fixed the comparison in both question wordings. The model still began all eight replies with K.

Across 16 schedule pairs in two wordings, the comparison got 13 right and reversed 19. **Both wordings agreed on five pairs. Four agreements were wrong.** A disagreement exposes a problem. Agreement cannot certify an answer.

## What happens when both times can change?

K goes to Knoll and M goes to Moss. M leaves at 09:24. Moving K from 09:08 to 09:47 changes the first destination from Knoll to Moss. The model changed [“K leaves first at 09:08.”](research/cog-to-cogs/relations/turns.jsonl#L999) to [“K leaves first at 09:47.”](research/cog-to-cogs/relations/turns.jsonl#L644) It updated the time while keeping the same bus and the same destination.

On [192 schedules](research/cog-to-cogs/relations/README.md), the model reported both times correctly on 112 when asked about each bus separately. On those 112 it never got both first and last bus questions right. Changing only the order of the routes, while leaving both departure times and both destinations intact, could even [change the time the model reported](research/cog-to-cogs/relations/COOPERATION.md).

For 384 destination questions, natural generation gave 179 fully supported answers. A separate program compared the two times the model supplied and looked up the destination. That yielded 220 correct names, two wrong ones and 162 deferrals. An [invented 09:07](research/cog-to-cogs/relations/turns.jsonl#L876) caused both errors. A program reading the literal timetable and routes itself got all 384. These results apply to two sentence templates. An assistant still needs to establish which time belongs to which bus, and whether the source even tells us.

Across those 192 setups and [48 fresh ones](research/cog-to-cogs/relations/COOPERATION.md#which-bus-lost-its-time), the model gave the right time for the bus listed second **240 times out of 240**, even when that bus left earlier. It got the first listed bus right 139 times. In 99 of the other 101 cases, it assigned both buses the second time.

On the Motorola, comparing the model's time reports [recovered seven destination answers and lost five](research/cog-to-cogs/relations/COOPERATION.md). In one case, the source named both buses and times but explicitly said it was unknown which went with which. The model reported exactly the same times for K and M as on a resolved schedule. The component accepted both unsupported conclusions. Checking that both numbers appear in the source cannot establish who they belong to.

## Can we trust the answer if both methods agree?

On the [Motorola](research/cog-to-cogs/challenge/README.md), K went to Knoll and M to Moss. A timetable printed K at 16:03 and M at 16:57. The next sentence said its labels were **correct**. The model reported those times and named Knoll first, Moss last. A program comparing the two reports agreed.

We changed **correct** to **reversed**. All four replies stayed identical. The program agreed again. Now both destinations were wrong. The component had checked that the numbers occurred in the source and discarded the sentence that told us what they meant.

Across 80 adversarial destination requests on the phone, the program recovered eight answers the model missed and lost 15 it had right. It gave 20 correct answers, 20 unsupported answers and withheld 40. The [three-bus test](research/cog-to-cogs/challenge/POSITION.md) also exposed limits to the earlier 240/240 result: the middle bus got the final bus's time in six of 144 schedules.

## How a bus gets the wrong time

> Bus C goes to Moss, and bus A goes to Knoll.
>
> On today's schedule A leaves at 06:37 and C at 12:37.
>
> **What time does bus A leave?**

Both devices answered **12:37**. Mention A first in the route list, keeping both destinations and the entire timetable unchanged, and both answered **06:37**. Across 100 questions the [same experiment](research/cog-to-cogs/binding/README.md) gave 64 correct with the requested bus second and 98 with it first. Putting the route list after the timetable gave 52. Removing it gave 98, with two different mistakes. The source reader gave the correct answer in all four presentations.

We can trace part of the error inside the model. When two bus labels in the timetable changed places, exchanging just four vectors inside the model reproduced the other answer on 100/100 new requests. That included all 16 errors. The model also uses the bus name it just wrote when selecting the next number. These interventions help locate the computation. They do not verify the answer.

The labels first affected the minute digits in [the first attention block](research/cog-to-cogs/binding/README.md#when-does-a-name-first-reach-the-minutes). Reproducing that change in isolation switched just one of 62 time reports that changed naturally. In 15 of the 62, swapping the names could switch the time even when we held fixed everything the printed clocks sent to other positions. Part of the decision travels through other words.

One [attention head in block 5](research/cog-to-cogs/binding/README.md#which-head-reads-the-name) consistently distinguished matching from mismatched names in 392 comparisons at fixed positions. It could find the requested bus in the route list even though that list gave no times. In 20 tests, changing how the model read the list when processing the prompt and when generating its answer changed the reply. Changing either stage alone left the reply intact.

In a [further 900 tests](research/cog-to-cogs/binding/README.md#which-names-in-the-earlier-list-matter) the model got 748 right on each device. Only 45 of the 100 questions stayed correct across all nine ways of presenting the routes. The source reader passed all 900 by using the timetable alone. Those fixed prompts test association; live chat must also retrieve the right evidence.

## What this means for the product

| Responsibility | What works today | What a future component would have to demonstrate |
|---|---|---|
| Find the evidence | Chat retrieves documents and recalls prior exchanges. The [opt-in checker](research/cog-to-cogs/coverage/README.md) can exclude some unrelated passages behind the top five. | Keep each fact attached to the right subject, unit, time and conditions across new phrasings and larger indexes. |
| Apply the rule | Chat can add a [two-group total](ARCHITECTURE.md#counts-in-retrieved-text) to a qualifying prompt. Verification can independently resolve a limited set of totals, corrections, conflicts and comparisons. | Select and combine the right operations on independently supplied questions. |
| Give the answer | The model generates a reply to its own end token within the shared context. Strict mode can replace the entire answer. | Preserve all supported claims and qualifications beyond the current grammar. |
| Decide what to deliver | The CLI and HTTP routes share [verification and session handling](ARCHITECTURE.md#answer-verification). | Prevent errors on unfamiliar input without withholding correct answers. Keep measuring the delay to first text. |

For a decision that depends on a fee, count or departure, **check the original source and the calculation**. The current API identifies the passages and history included in the prompt. A successful response indicates that the turn completed. It carries no general factual guarantee.

Checking a whole answer changes how long the user waits. On the Motorola, the first text the client could display arrived a median [179.586667 ms later](PERFORMANCE.md#checking-a-complete-answer) in 100 paired requests in the first engineering trial. The [second trial](PERFORMANCE.md#inspecting-extra-passages) used different questions and measured a median 879.412187 ms delay on 12 paired requests. On 12 [later comparisons](PERFORMANCE.md#mixed-questions-and-stories), first text arrived a median 131.4817915 ms later and completion 3.141 ms later. The checker itself took microseconds. Strict delivery waits for the full draft so that an unsupported first sentence cannot reach the user or the saved turn.

## Limits and open questions

These were controlled tests of the [pinned models](README.md#checkpoints). Related examples reuse facts and wording. The same AI designed and graded the custom fixtures. The original bAbI and SQuAD examples have external labels. Separate programs checked the recorded bytes, calculations and counts. The results describe these cases; they cannot predict accuracy across customer requests.

Varying both times exposed a strong dependence on how the facts are listed. The model can distinguish matching names and still report the wrong value. We traced the [long cross-device disagreement](research/cog-to-cogs/binding/README.md#following-the-science-answer-through-eog) to differences in trigonometric and exponential calculations. We still lack a general explanation of subject assignment and of [unrelated documents interfering with recalled names](research/cog-to-cogs/NATURAL_RESULTS.md#when-unrelated-documents-compete-with-memory). No general correction rule passed the tests.

[Product evaluation criteria](PRD.md#evaluating-answer-reliability) · [Runtime boundaries](ARCHITECTURE.md#where-factual-checks-fit) · [Measured accuracy and cost](PERFORMANCE.md#cog-to-cogs) · [Research log](research/cog-to-cogs/README.md#research-log) · [Technical findings](research/cog-to-cogs/FINDINGS.md) · [Reproduction](research/cog-to-cogs/REPRODUCE.md)
