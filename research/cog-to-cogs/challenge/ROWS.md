# Study 26 — Is the edited position enough?

**RAW.** [Study 21](../relations/INTERVENTIONS.md) tested changing minutes across a fixed time within one hour. Six eligible pairs transferred the entire new time reply by exchanging only the edited row. Both routes and their order were fixed. **NODES.** Distinguish the location edited, the component of time edited, the value stated, the subject receiving it, and differences in wording.

**REFLECT.** A particular token can carry enough information to change a continuation on easy prompts. One row could fail when the other bus has the same minute, or when the changed token is the hour. Copying the right numbers separately could even yield a time that belongs to neither bus. A two-sided success condition selects favorable cases; report the unconditional counts.

## SYNTHESIZE

Lock before examining responses from studies 24–25. Use only the unchanged CPU [probe and controls](../relations/CAUSAL.md). Fix K to Moss and M to Knoll, the opposite assignment to study 21. Cross both route orders, both timetable orders, the identity of the edited bus and asking about that bus versus the fixed bus. Test two separate changes:

* **Minute:** 16:03 → 16:57, other bus fixed at 17:03. The first endpoint shares its minute with the other bus. Chronology stays fixed.
* **Hour:** 16:03 → 17:03, other bus fixed at 16:57. Chronology reverses. The changed row is two positions before the minute. Its five-token window includes the bus label.

Use the eight historical time-question token templates with just the four clock token positions set to the new values. Freeze the exact input IDs. Require all 64 endpoint prompts, complete continuations, token IDs to EOG and text to match the independently collected study 24 observations. Use those sealed grades. Two threads, 3,072 context, greedy without output cap. Run all 32 subsets of the five changed positions after block 1, both intact endpoints and the four reverse-start controls. Repeat the first two cases under ASan/UBSan with the same release libraries. No other runs, no handset or real session.

For questions about the changed bus, count supported distinct endpoint pairs separately by edit type. Test the claim that row 0 alone transfers both exact continuations on every eligible pair, with at least one eligible per edit type. Test separately whether row 0 determines the continuation under **every** setting of the other rows. The first criterion can pass while the second fails. Count minimum subsets for both directions and changes of the full sequence on single-position edges. Use the same outcomes on the fixed bus as a negative control. Also compare the first unique time string in each answer when exactly one distinct clock is present. Missing or multiple times cannot establish time transfer. Report mixtures that produce neither endpoint continuation or a clock missing from the union of the input schedules. No grades on mixed states. This design changes more than one feature across the hour and minute experiments; a difference between them cannot by itself establish why it arose.
