# Moltar and determinism · RAW

**Design brief.** Can a phone answer a question, identify the evidence for the answer, and reproduce that decision after a restart or on a different processor? The unit of analysis is a complete turn, including what the next turn can observe. This exploration follows the [Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/main/LMM.md). The inputs are the native Moltar implementation based on `b4b5a6e`, the local evidence experiment, and its archived M4 and Moto G Power runs.

## Starting observations

The lab freezes old maps for two days. That establishes a duration. A nearby sentence can specify the temperature of film. A correct search can return both sentences, a correct number parser can find a temperature, and an answer can still assign that temperature to the maps. The missing information is the relation between the object and the measurement.

The reverse failure also occurs. Moltar selected the sentence containing the correct negative map temperature and generated `UNKNOWN`. On a separate question it returned both `13` and `UNKNOWN`. Passing a number between components as prose permits it to be discarded, misapplied or contradicted.

The definition of “same input” is consequential. Repeating the same text in a live session changes the available history. A document can be appended, a session reloaded, or the requested response budget changed. An identical chunk number can refer to different text in two indices. An earlier answer can reappear as conversation context. The same snapshot and the same words are separate requirements.

## Questions to settle

- Which decisions already repeat across the M4 and Moto, and where do the underlying numbers differ?
- What happens if the neural generator is replaced with literal copying after selection? Which errors disappear, and which become more dangerous?
- Can five returned passages establish that there is no sixth conflicting passage? What evidence of completeness would suffice?
- How should an explicit correction differ from two independent, conflicting observations? Should order of arrival ever decide?
- Can conversation memory retain an answer without turning it into evidence for itself?
- What can a local program guarantee if the original source is incorrect, the user means something else, or a required record is missing?

The current constraints are local operation, frozen checkpoints, unchanged default behavior, and separate reporting of retrieval, support, answers and persistence. The test should allow a negative result.

[System map →](moltar_nodes.md)
