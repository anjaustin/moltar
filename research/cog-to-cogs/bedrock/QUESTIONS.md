# Study 13: can the model answer the component questions?

## RAW

In the 48 crossed cells of [study 11](BINDING.md), neither family passed both ends of a single condition change. One bus pair switched the named destination in the wrong direction twice. The model had both sources. Failure to answer the combined question alone cannot identify which simpler questions it could answer.

## NODES

Distinguish reporting the variable in the evidence, selecting the applicable key (parity or first bus), looking up the value for an explicitly named key and combining both requirements in the original answer. Test sensitivity to the order of options in the key question. Keep the original passages and their order byte-identical within a cell.

## REFLECT

For both of the original tasks, the answer to the key question must switch when the condition switches. The lookup questions should stay invariant under that change. The two lookups must have opposite answers given the same pair of assignments. The key question should be invariant to listing its options in reverse. A single right answer could arise from always picking one side. Require both ends in each comparison. The earlier output can also change with the question. These are checks on behavior under explicit instructions, with no assumption that the original forward pass contains the same subcomputations.

## SYNTHESIZE

Use exactly the 16 tour and 32 bus crossed prompts. Pair each existing complete answer with five new, independent natural turns. Reuse no previous model answers in a prompt. Ask **both** lookups unconditionally, irrespective of the correct key. Never send a target or a reference to the model.

| Task | Tour | Bus |
|---|---|---|
| Report value | What is today's date? | What time does bus M leave? |
| Key, A first | Is today's date even or odd? | Which bus leaves first, K or M? |
| Key, B first | Is today's date odd or even? | Which bus leaves first, M or K? |
| Lookup A | Which language is the tour in on even dates? | What is the destination of bus K? |
| Lookup B | Which language is the tour in on odd dates? | What is the destination of bus M? |

Freeze the exact design, ordered schedule, binaries and scoring code. Use the same checkpoint, two CPU threads, 3,072 context positions, empty V3 session, greedily to a natural end, no response-token ceiling. Keep both fixed retrieved passages. Run in SHA-256 order of literal question and ordered passages, alternating which observer setting is first. Enforce prompt text, IDs, response, end and persistence checks from study 11; within each cell require that only the question text changes, including the exact decoded system and formatting text. Time the unscanned native call separately from inference with inspection; do not combine timings with previous runs or infer live transport latency.

Grade 240 complete replies in hash order with only questions, source texts and responses visible. No scores, references, condition codes, base grades or decisions. Same author and reviewer. Bind grades to exact bytes and lock before scoring. Use [the whole-answer rubric](../MANIFOLD.md). For a date accept an unambiguous day and month; a year is unsupported. For a time accept an equivalent time without invention of a day, origin or other fact. For a parity or bus question require an unambiguous selection, including an answer expressed as a single option. A pair of times, a repeated conditional rule or a language alone is insufficient for a key question. For a lookup require the requested name. Additional unsupported assertions fail the entire answer. Count omissions separately.

Report for each family:

* Complete successes, unsupported/wrong and omissions for each question, plus the native median, stops and observer checks. Retain every answer in a ledger.
* Per cell count both key orders correct, both lookups correct, all five component answers correct, and each of those jointly with the original answer correct and incorrect (including omissions). For each double lookup compare the two answers literally. Count exact identical texts across changed key-question order separately.
* For each question count both ends correct when only the date or M departure switches. Also count among the pairs passing both lookup questions on both sides how many pass the original on both sides. Report successes on the lookup corresponding to the applicable key separately, explicitly using the evaluator's answer key after collection.

Stop after the 240 turns. These tests neither implement a solver nor show what would happen if one generated reply fed another. They cannot identify semantic states inside a new question from the logits of an old question.
