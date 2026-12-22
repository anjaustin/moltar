# Study 11, second lock: what determines the name?

Use fixed evidence, independent empty sessions, ordinary greedy chat with the unchanged checkpoint, two CPU threads, 3,072 context positions and natural completion. Test the two historical templates only. No prompt rewriting in production and no tuning. Seal the schedule, arms, code and tools before new answers. Compare the [old records](../distinction.jsonl) only after establishing byte equality. Include the replicated cells in the finite tables and separately report fresh cases.

## Finite domains

* In the historical Welsh-first, rule-first wording, use **each two-digit June date** `01` through `30`. Preserve leading zeros.
* In the historical K-first, routes-first wording with K at 09:15, use **every non-tied departure minute** for M between 09:00 and 09:59 inclusive. Exclude 09:15 because neither departure precedes the other.
* Check the actual tokenization and every natural choice and stop. Count distinct prompt lengths, answer sequences and V3 snapshots. Report winners and the range of the candidate margin over each complete domain, including the first language and the final one separately.

## Crossed controls

Hold the two option names fixed. Vary these factors independently in the same input templates, reusing cells in the finite domains wherever identical:

1. **Condition:** 14 or 15 June; M departs at 09:05 or 09:25 with K at 09:15.
2. **Assignment:** exchange the two languages between even and odd dates, or the two destinations between K and M. This changes the answer for either condition.
3. **Listing:** reverse the two assignments together with their keys, preserving their meaning. Use “Bus X goes to …, and bus Y goes to …” either way.
4. **Passages:** place the assignment rule before or after the description of the condition.
5. **Schedule (bus only):** mention M before K in the timetable with each time kept with its bus. Keep the two grammatical slots as written.

This yields 16 tour and 32 bus cells. The fixed historical schedule and route order with the two minute values is one pair in this table. The 48 cells overlap the 89-cell domain check in four places. Run the 133 unique requests in SHA-256 order of question and ordered texts. Alternate which inspection setting runs first. The observer has no target. Require equality of prompt, selections, pieces, stop and stored V3 between the two settings. Preserve all results. No retrieval or HTTP here; time the original unscanned native call with the model loaded. No performance comparison between machines.

## Natural answers

Review all 133 replies by the [whole-answer rubric](../MANIFOLD.md) with grades, targets, factor codes and scores hidden. The author is also the reviewer. Repeating the rule without deciding the language is an omission. Merely naming a bus without its destination is an omission if that bus actually leaves first. An invented point of origin, unsupported assertion or wrong choice fails even with a correct conclusion. Seal the sheet before scoring. For each factor compare both ends along every edge of the table. Count both passing, exactly one passing, both failing, whether the text changed and whether a unique option in the last sentence changed, with separate deferrals. Compare the readable decision with the first named option and the correct option. The decision reader cannot evaluate other claims.

## Matched prefixes

In separate scratch forward passes after free generation, hold the output prefix identical across each comparison. No sampling or continuation from the injected history. Capture all logits with the [callback-neutral probe](../distinction_layers.c). Record the frequency with which free generation actually reached each prefix. Where it did, require the next selected token and its probability to match the replay.

* All 133 prompts: use the first four tour tokens (“The tour is in”) or eight bus tokens (“The destination of the bus leaving first is”) from the previous free answers. These choices need not constitute a final answer.
* Each tour prompt in the finite domain: also use the actual 19-token historical prefix ending “Today's tour is in”, with Welsh first in its even-then-odd list.
* Each of the 16 crossed tour prompts: use **all four** 19-token histories from crossing the order of parity words and the order of language names in the prefix. Use only the existing single pieces at the two language and two parity slots. Some histories contradict the prompt; they test dependence on earlier output. A replay following a contradictory prefix is never scored as a natural answer.

Count vocabulary winners and signed logit margins (Welsh minus English; start of Knoll minus Moss). Compute winner changes along every crossed factor, varying previous language order and previous parity order separately. Repeat the scalar output check on all unique matched positions. Keep all neutral and causal checks separate. These finite results apply only to the measured checkpoint, arithmetic, questions and prefixes. Stop after the defined domains and crossed tests. Any newly exposed causal ambiguity must be named, with a discriminating control proposed.
