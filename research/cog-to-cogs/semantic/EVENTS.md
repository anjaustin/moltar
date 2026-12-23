# A second reading of the source

While collection was running, before looking at predictions, labels or
scores, I read the field goal contexts for all 86 primary paragraphs.
[events.txt](events.txt) is my transcription in order of mention. Index
by first appearance in the reserved training then development questions.
Positive integers are made kicks. A negative sign denotes a distance
mentioned without a successful kick. The reviewer and implementer are
the same AI. This is an independent reading of the passages relative to
the program output; it is not independent authorship or human review.

I searched for other kick descriptions and checked anomalous contexts
in the source. Include the first member of each joined pair, including
the shortened forms in reports 12, 26 and 83. Exclude the touchdown
passes in 31. Include the 19-yarder attributed to Suisham in 57. Count
the explicitly wide or missed kicks in 8, 14, 56, 61 and 68 as unsuccessful.
In 50 the 52-yard kick was set up, a timeout was called before it could
start and the next try was no good. Do not count it as made.

Apply the literal edits from the reservation to their actual byte
positions, retaining the annotations of unedited mentions. A change in
the literal values may not affect the correct answer. Count a failure
against the frozen numeric target even when the target is wrong. Also
score the answers against made kicks alone and check that every selected
position is justified and the entire inventory is right. A right number
can survive a wrong intermediate representation.

Adapted from [DROP](https://aclanthology.org/N19-1246/), Dua, Wang, Dasigi,
Stanovsky, Singh and Gardner, NAACL 2019. The event annotations are
distributed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
