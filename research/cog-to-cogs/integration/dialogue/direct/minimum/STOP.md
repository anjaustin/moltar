# A lower bound for completing a new multi-unit answer

This is an additional diagnostic motivated by reading the END circuit.
Keep the primary plan and its measurements separate.

With zero weights the default after any opening is END. A one-word
pointer lesson supplies no continue error. A longer pointer lesson
supplies only positive continue updates. The terminal choice is already
correct at the start of the turn, and all decisions are taught before
any weight changes. Feature 35 is present at every stopping decision.
Consequently every pointer path continues forever after such a first
lesson. A recall lesson cannot teach continuation. One lesson can
therefore never produce a *completed multi-unit pointer reply*. This
bound concerns the current rule and the direct reader's literal units.

To test sufficiency of two distinct presentations, start blank on each
training conversation with at least two turns. Teach its first two
turns in order with answer-only supervision, advancing state as in the
corrected reader. Use the ordinary sum of the two post-turn snapshots.
Re-present the same two questions with the reader's own intervening
reply evidence, with no further teaching. Count literal, completed
multi-unit pointer matches on those two turns. This measures immediate
reproduction. Measure transfer separately on the prefix recordings.
