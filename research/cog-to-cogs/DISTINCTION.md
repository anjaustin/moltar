# Can an observer detect a lost distinction without the answer key?

Study 10. Keep [study 9](MANIFOLD.md) intact. Freeze this protocol, the observer, scoring and replay before running the new prompts. This is a local experiment. No serving changes.

## Give the observer a relation, never a reference answer

The [tour](natural.jsonl#L59) and [bus](natural.jsonl#L71) are known failures. Each original pair differs at one prompt token, needs different answers, and produces identical reply and V3 bytes. A monitor restricted to one reply cannot tell the right member from the wrong one. A comparator can test a weaker proposition: **can both answers satisfy the required relation?** This is a metamorphic test. It needs a valid transformation contract. It cannot infer relevance from the existence of a changed input alone.

Give the comparator only two decisions and one bit: must differ or must agree. On a violation, flag the **pair**, never a particular answer. On agreement, report consistency only. On an unreadable decision, defer. Compare literal whole-response equality with extracting the unique option in the final nonempty sentence, case-insensitive, at word boundaries. The extractor sees an unordered set of possible names. It receives no mapping to inputs. It can misread a negation or a later explanation. Never use the recorded probability or target to choose an option.

Blind transfer: on the 30 blocks of study 9, before reading any of their grades, apply only literal equality to base vs nuisance (must agree) and base vs change (must differ). Exclude boundary variants. Report false alarms on two passes, flagged pairs with a failure, misses and clear pairs with two failures. Wording can change without a factual change. The relation bit comes from the experimental design. Do not use the other case as a policy input in study 9.

## Two controlled experiments

Use the actual two texts and ranked IDs `[1,0]` from the archived prompts. Substitute only the day field or the departure minute. Hold retrieval fixed, as in the earlier fixed-evidence experiments. Require each prompt within family to have the same length and differ at exactly one position. Compare against the sealed historical bytes at days 14/15 and minutes 05/25. Keep these four replications separate from 36 new combinations. This tests two mechanisms on two wordings.

* Tour: days 10 through 29 June. Ten change pairs `(10,11), (12,13), ...`. An increment of one flips the specified language. For the ten same-answer controls join neighboring pairs, matching the earlier days to each other and the later days to each other.
* Bus: K leaves at 09:15. M leaves at minute 05 through 14 or 16 through 25. Ten change pairs `(05,25), (06,24), ..., (14,16)`. The order of departure reverses. Form ten same-answer controls the same way as for the tour.

Use the pinned model, two greedy CPU threads and 3,072 positions. Run full natural generation with the production prompt builder and chat loop, alternately with and without a passive score scan in fresh V3 sessions. Require identical prompts, selections, EOG, answer pieces and stored bytes. Keep this separate from HTTP timings. Record native call times with fixed passages and an already loaded model. Time both comparators together with the responses in memory after one warm-up, ten alternating passes.

Grade full original drafts as in [study 9](MANIFOLD.md). Hide scores, relations and references. Seal the hash-ordered sheet before scoring. Require the same full-answer judgments on all four exact replications. Evaluate each detector against both the required decision relation and pair failure (at least one failed full answer). Record failure on only one side separately from failures on both. A pair flag does not justify withholding both answers in production.

## Where can the distinction be measured?

After free generation replay every recorded prompt at the original shared prefix immediately before the final language choice (19 tokens) or first destination piece (8 tokens). These are historical prefixes. The bus choice can take multiple tokens. Do not count the replay as an answer. Record whether each new answer actually reached that prefix and, when it did, require the same greedy selection and selected probability. Capture the entire next-token score vector, 16 normalized operator inputs and the final normalized vector at this position. Compare every logit with callbacks off vs on. Supply no candidate labels or target tokens to replay. Inspect the two historical continuations only after capture.

Measure byte equality of each representation, logit equality, greedy equality and total variation distance of the two full softmax distributions. For every view report how often an input change is visible but the winner is unchanged. For the historical contrasts also report the score of the winning piece, its strongest competitor and the first distinguishing piece of the other name. Distinguish a change in token preference from a change in the final answer.

Ask whether nine other change pairs predict the orientation of a held-out pair. At each layer and across all logits take the difference of the two vectors per pair. Dot the held-out difference with the sum of the other nine differences. Count positive, negative and zero alignments. Use raw vectors, no tuning, no classifier training on answer labels. The ordering within a pair supplies a partition of the inputs. Enumerate all 512 relative sign permutations of the ten differences at the two fixed endpoints (final norm and logits), counting assignments with at least the observed number of positive leave-one-pair-out alignments. This is a descriptive symmetry baseline. A shared direction could encode the numbers themselves. It does not identify a parity circuit, prove semantic understanding, or show that a layer caused an error.

**Decision:** a useful warning must catch at least one held-out pair failure in each family with zero false warnings on two correct answers. Report all missed failures, consistent wrong answers and deferrals regardless. If the warning works, retain it for testing controlled transformations only. A single-request confidence policy requires independent validation.
