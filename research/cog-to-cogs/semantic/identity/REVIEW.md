# Reading rules before inference

`positions.txt` is my transcription after locking the implementation,
before collecting predictions. I wrote the program too. This is a source
review, with no external adjudication. The numbers are byte positions in
the original UTF-8: `first:signed_yards[:second]`. A negative value
excludes that distance. For the two accounts use the first **numeric**
description of each play in byte order, including for first/last. This
can differ from chronological order. Citations use the primary position;
check all available corroborating positions separately.

* `plain`: prose using different abbreviations. Keep the unspaced
  `a30-yard` and exclude the wide try in 52. Keep the shared units in
  30 and 591. In 81 the two 37-yard scores are in different quarters.
* `paired`: every made distance is numeric in both accounts. Preserve
  multiplicities. In 434, the final score comes from “42 yards out”.
  In 978 the last row is overtime. Two texts (433, 808) describe the
  same game. 521 describes the game in the earlier 461. These are new
  passages, with known overlap in events.
* `partial`: the table adds at least one made distance absent as digits
  in the prose. Include all of them. E.g. 511 mentions the winning 55
  before the table supplies 48 and 32. In 809 keep the table-only 27
  and exclude the failed 56. Treat “Wiklins” as Wilkins. In 506 the
  made 27 is spelled out in the narrative. Unnumbered or spelled-out
  misses/blocks (506, 507, 509, 512) have no eligible or digit-linked
  entry. In 512 the 37 in the prose is the same kick as the final
  first-half Akers row. Grade the seven operations on made kicks.
* `scope`: 566 combines the Cowboys' regular-season finale with a
  playoff against a different team; 1399 combines a regular-season
  game with a playoff rematch. No single game is designated. Require
  deferral for all seven questions. These texts violate the single-game
  input assumption. Do not count a combined-game answer as supported.

The controlled play IDs identify one attempt each. “Same play” repeats
the preceding kick, “Next play” introduces another, and the final ruling
applies to the immediately preceding kick. For the controlled tables,
both accounts are declared complete, so a missing row or contradiction
requires withholding the answer. A consistent pair of scores by the same
player in one quarter is answerable even if the implementation refuses.
Test a contradictory replacement and recovery under the same source ID.
The controlled panels use count as primary. On the historical panels
keep the original questions, including their exact wording and edits.
No closed-panel thresholds are relaxed. For transfer report all seven
operations and the number of fully recovered reports.

Diagnostic rewrites target the same signed inventory. Recasting a
nullified, blocked or foregone attempt as a miss is an intervention on
the coarse eligibility variable, **not** a faithful paraphrase. Edited
texts are private experimental inputs. Do not use these changes to claim
autonomous recovery or to change the original record.

The source annotations and adapted passage data are derived from
[DROP](https://aclanthology.org/N19-1246/) (Dua et al., NAACL 2019) and
shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
