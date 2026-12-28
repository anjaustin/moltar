# Access to timetable facts in a frozen model

Exploratory follow-up to [selection](../selection/README.md). No changes
to weights, no learned parameters, no screening, no reserved tests or
handset work. Lock this plan, [generator](displays.py), [readout](readout.py),
[collector](collect.py), historical hashes and every prompt before scoring.
Retain all grades including failures. Do not select a setting on these results.

## Motivation

The earlier joint score assigned each time to exactly one bus. Adding an
arbitrary constant to a time's log score for every query cannot affect
that assignment. Subtracting each column's mean log score from that
column, then choosing independently, reached 285/288 prose and 274/288
board turns on those exposed inputs. We also examined the log of the
arithmetic mean probability and the maximum as offsets. That retrospective
check motivates a fresh test of centering, with no fitted constants.

## Matched evidence

Random seed 902451. Use 48 new numerical blocks, with three clock values
and route IDs per block, one absent ID and one common prefix for the
four-digit challenge. All 144 clock values are unique across blocks.
IDs exclude the previous selection prompts and the original transit
keys. Earlier diagnostic IDs and times may recur. Exclude all prior full
prompts. Half the blocks use one hour and three minutes; half use distinct
hours. In each group half have one `:00` or `:30` value before duplication.

In a pair hold the entire time list, ID counts and questions fixed while
moving only the IDs. Randomize the display order and which member comes
first. Three structures:

* **Unique:** three different times; all three requested answers change.
* **Shared:** two buses leave at the same time. Two answers change and
  one stays the same.
* **Repeat:** one ID and one time each appear twice. One display says
  `A x, A x, B y`; the other says `A x, A y, B x`, up to order. The
  correct replies for A are x and CONFLICT, and for B are y and x.
  Counting repeated IDs cannot distinguish the cases.

Each structure includes one absent query per display. For each format
there are 336 changed pairs (144 + 96 + 96), 48 stable present pairs,
720 answerable turns, 48 conflicts and 288 absent turns. Report absence
separately. Formats: the earlier prose and board, a new dispatch message,
and the same board with four-digit labels differing only in the last digit
within each block. Assess the last two separately as stress tests.

## Scores and decision

For each display and its two cyclic rotations of intact lines, score
each distinct printed time through EOS for each distinct ID, as in the
prior experiment. Use one ordinary lookup prompt per ID, with no answer
list or fallback clauses. The external reader receives only two sorted
bags extracted separately from the evidence and the score matrices. No
positions, line membership, correct pairing, partner display, other
format, answer key or missing-query scores. Absence is decided entirely
outside the model by ID membership. Assume precisely three reports of
one ID and one time each. A literal grammar parser verifies the inputs.

* **Raw** and **center** pick the highest complete log score for the
  query, before and after subtracting the average log score per candidate
  over distinct queries. Both allow the same time to win for several
  buses. Neither can output CONFLICT. **Mean** and **recenter** use the
  sum over rotations, equivalent to averaging for these decisions.
* **Match:** enumerate each unique pairing of the two bags, retaining
  multiplicity. Maximize the sum of the three associated scores, using
  only the original order. Return CONFLICT when a bus gets two distinct
  times. Equal repeated reports support one time.
* **Rotate** (primary) uses the same matching rule on the sum of scores
  across the three orders. **Agree** additionally tests a conservative
  policy: only use an answer if the three individual matches agree on it.
  Tied best mappings yield only answers they have in common. Every
  abstention fails strict accuracy; report coverage separately.
* **Bags** sets every model score to zero, testing the contribution of
  the inventories alone. No fixed function of the inventories and
  requested ID can pass a changed pair.

Primary endpoint: strict changed-pair accuracy of rotate on the board
format, against match on the same 336 pairs. Estimate both levels and
the paired difference. Require at least 95% on changed pairs in **each**
structure in both board and prose, at least 95% on stable pairs and no
more than one unsupported clock answer on 48 conflicts per format to
call the method reliable on these fixtures. Require a positive paired
95% lower bound to claim a benefit from rotations on boards. Apply the
same absolute thresholds separately to both stress formats. The
independent centering diagnostic compares with raw on the 240 changed
unique and shared pairs per format. These comparisons cannot establish
general reliability or a neural mechanism.

## Free generation and validation

On the first 24 balanced blocks, use the 144 unique-time turns in all
32 combinations of five binary changes: time first vs ID first, table
with header and line breaks vs prose, route vs bus throughout, question
clause, and output instruction. A time-first sentence requires an
introductory “At” and punctuation. Report all cells, marginal changes
over the other four factors and the layout-by-order interaction. Five
further checks remove the header, flatten the rows or remove pipes from
the board, or give prose line breaks or a header. Also ask all 2,112
queries in prose and board with explicit fallback rules. Greedy, stop
within 24 tokens, exact answer after trimming surrounding whitespace.
Do not conflate free replies, candidate selection and external decisions.

10,000 paired percentile bootstrap draws (Python Random 719303, `choices`
with replacement within block indices 0,1,2,3 modulo 4 in that order).
Use 48 whole blocks, or 24 for the factorial; preserve all queries,
versions, rotations, formats and methods together. Report ordered draws
250 and 9,750. Descriptive intervals, no multiplicity correction.
Check the first four numerical blocks independently with uncached
single-prompt generation and unpadded output-head cross entropy. Keep
the original grades. Archive observations and hashes; delete temporary
environments and weights.
