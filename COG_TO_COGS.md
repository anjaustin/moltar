# Cog to Cogs: what can Moltar reliably answer?

**Moltar can quote the right rule and still give the wrong answer.** We want a more dependable assistant on the same phone, with the same 350M model. The approach we’re testing is to let the model handle language and give specialized components responsibility for calculations, comparisons and factual checks. Each “cog” has a specific job, a way to check its work and a reason to decline when the evidence falls short.

**Status after 18 studies:** a component can solve some tightly defined problems from the evidence alone. We have no general way to decide when to trust the model outside those limits. Ordinary chat still generates its own replies. The experimental answer checks and corrections remain outside the default product.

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

## What this means for the product

| Responsibility | What works today | What a future component would have to demonstrate |
|---|---|---|
| Find the evidence | Chat can retrieve documents and recall prior exchanges. | Keep each fact attached to the right subject, unit, time and conditions. Preserve corrections and conflicts. |
| Apply the rule | Chat can add a [two-group total](ARCHITECTURE.md#counts-in-retrieved-text) to a qualifying prompt. The model can still contradict it. | Establish the inputs, perform the operation and say which requested facts remain unknown. Test the component on its own. |
| Give the answer | The model generates a reply to its own end token within the shared context. | Preserve every checked fact in the final wording. Check for unsupported additions, omitted parts and lost qualifications. |
| Decide what to deliver | The CLI and HTTP routes share generation and session handling. | Define what happens on deferral. Measure correct answers lost, errors released and time to first text. Keep displayed and stored answers consistent. |

For a decision that depends on a fee, count or departure, **check the original source and the calculation**. The current API identifies the passages and history included in the prompt. A successful response indicates that the turn completed. It carries no general factual guarantee.

Checking a whole answer can also change how long the user waits. In the [host trial](PERFORMANCE.md#cost-of-checking-an-answer), waiting for the draft before releasing text delayed the first text the client could display by a median 45.832 ms. The Motorola measurements cover ordinary chat. We have no handset timing for that experimental check.

## Limits and open questions

These were controlled tests of the [pinned models](README.md#checkpoints). Related examples reuse facts and wording. The same AI designed and graded the fixtures. Separate programs checked the recorded bytes, calculations and counts. The results describe these cases; they cannot predict accuracy across customer requests.

The bus study held K’s time fixed. We still need to distinguish a preference for particular numerals from a comparison of two times. We also lack an explanation for the [long answer that diverged across devices](research/cog-to-cogs/NATURAL_RESULTS.md#motorola-replication) and for [unrelated documents interfering with recalled names](research/cog-to-cogs/NATURAL_RESULTS.md#when-unrelated-documents-compete-with-memory). No general correction rule passed the tests.

[Product evaluation criteria](PRD.md#evaluating-answer-reliability) · [Runtime boundaries](ARCHITECTURE.md#where-factual-checks-fit) · [Measured accuracy and cost](PERFORMANCE.md#cog-to-cogs) · [Research log](research/cog-to-cogs/README.md#research-log) · [Technical findings](research/cog-to-cogs/FINDINGS.md) · [Reproduction](research/cog-to-cogs/REPRODUCE.md)
