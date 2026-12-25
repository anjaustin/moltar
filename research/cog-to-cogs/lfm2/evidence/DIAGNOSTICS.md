# Additional checks, separate from the planned decisions

Before opening the new validation scores:

1. Measure the capacity of the four arbitration bits. With proposals
   fixed, the entire class of deterministic disagreement tables has
   `2^(2^4) = 65,536` members. After grading, enumerate their paired
   exact counts, losses among the prior 189 pairs and recoveries among
   the 64. Count the tables meeting the strict criterion and derive the
   minimum unavoidable cost of one recovery directly from the addresses.
   Use labels only for bounds. Never deploy or issue a prediction from
   a table chosen by this diagnostic.
2. Isolate the draft membership input. Hold the final incumbent and both
   MEM gaps fixed. Replay the growing sequence of observed native IDs
   through the end signal. At every prefix, re-tokenize the decoded text:
   a later piece can extend the last word. Recompute membership and the
   resulting tentative vote. Track incomplete UTF-8 prefixes separately.
   Require exact reproduction of the final vote. This measures a pathway
   from GEN's observed output. It neither inspects nor intervenes on
   hidden LFM2 tensor values. Only a naturally completed draft supplies
   an answer for grading.
3. Rebuild passage votes, winning and second positions and the saved
   fields directly in Python from raw passages and questions. Repeat
   the offer, observation, decision, grade and rank checks separately.
4. Distinguish changing a draft from extending a passage. After a
   label-free check of the first two positions, compare every original
   interval to its score in the extended passage. Locate changes of
   winner in the original text, across the join or inside the addition.
   The join is a diagnostic boundary and never an input to the scorer.

These checks do not change the [plan](PLAN.md), candidate scores,
features, arbitration lessons, thresholds, votes or objective.
