# Reader diagnostic: which clock belongs to which bus?

**RAW.** In the [original verification panel](../verification/cases.jsonl)
four pairs of timetables give the same printed times and routes. Within a
pair only the word `correct` or `reversed` changes. The archived draft
stayed the same for both members of each pair. The checker changed its
answer. We know these outcomes before this diagnostic.

**NODES.** Separate the question's requested order, printed minutes, bus
and destination identities, effective minutes attributed to each bus,
conclusion, accepted evidence and final decision on the archived draft.
These are observable fields of the opt-in C reader. No claim about the
model's internal algorithm follows.

**REFLECT.** Does checking the draft catch a mistake made when assigning
the times? Use the same text, source IDs, question and draft. In a private
copy of the parsed state, replace each effective time with its printed
time before the comparison. Preserve both bus names, both route facts,
the rule label and the remainder of the computation.

**SYNTHESIZE.** Lock the current reader, probe, cases and archived reviews.
Run every `labels` case (0, 1, 8, 9, 16, 17, 24, 25) in both document orders.
Require the archived host and phone draft bytes to agree. Check the two
intermediate assignments per case against the printed text and the one
changed word. Require the intact staged calculation to agree with the public
reader's answer, source mask, reason and decision. Count strict answers,
both-correct pairs, incorrect `keep` decisions, and lost correct drafts in
each condition. Report both orders separately. This is an offline fault
diagnostic on known cases. No new inference or modifications to chat.
