# P0 follow-up: Does a larger distraction matter?

The initial study revealed two patterns after grading. All nine errors with the total in the prompt involved a larger unrelated number. With no note, Mosaic passed 10/12 free answers but the correct number never led the four alternatives after `The Mosaic has `. Its free answers opened with `The Mosaic contains `. Neither observation was a prediction of the [first study](PROTOCOL.md).

Freeze these follow-up rules before opening new replies. Use the [new families](neighbors.json), the same M4 build, the same two-passage structure and the same grading criteria. No threshold tuning. Keep these results separate from the original set.

1. **Primary:** For each of 12 new subject/total combinations, compare two questions with the production note. Change only the unrelated number from the correct total minus one to the total plus one. Require identical passage order, equal length and exactly one changed prompt token. Count both-pass, both-fail and both directions of discordance. The predicted direction is more passes lost than gained when the unrelated number increases. Report the same comparison without the note. A tie or reversal fails the directional prediction. Count copies of the unrelated value independently.
2. **Prefix control:** After grading, replay each prompt with `The {subject} has ` and `The {subject} contains `. Keep the four possible totals for that family fixed, and verify the token sequences of the two prefixes. Report changes in the correct number's full-vocabulary rank and four-way preference. The two distractions are outside the four choices, so compare the chosen number directly with the unrelated count as well. Do not compare absolute four-way accuracy against the first study's different candidate set.
3. **Detector transfer:** Run the original frozen decimal-and-noun check on the new production-note replies. Publish every miss and false alarm. Include the free reply in the record even if it conflicts with the note.

The comparison tests one small change in the numerical value on either side of a fixed answer. Token identity also changes. Even a consistent result would leave the mechanism open.
