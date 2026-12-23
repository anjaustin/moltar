# Does the model need to see the route first?

**RAW.** Across 64 old clock questions and 100 with new letters and times,
all 28 mistakes were on requests for the second bus in the routes and the
first in the timetable. In that second panel changing the route letters
also changed which bus went to Knoll.

**NODES.** Fix five previously unused pairs of letters crossed with ten
new time pairs. Assign one letter to Knoll and the other to Moss. Alternate
the requested bus. In each pair swap just the two timetable labels. Keep
both routes true and the same number of prompt tokens in the first three
conditions. Present the route mentioning the requested bus first, second,
or second with the entire route record after the timetable. Finally remove
the routes. Never use the required clock to choose a condition.

**REFLECT.** All four inputs for each question have the same correct
answer. Check native tokenization and the exact samples through EOG on the
host and phone. Require four unchanged historical controls and the first
group in a sanitizer build. Score the complete sentence with the same
grammar as the [first test](FRESH.md). Record every other form, without
regrading. Check the text reader and source mask on each condition. No
retrieval, response budget, internal changes or reranking of answers.

**SYNTHESIZE.** Report all four accuracies, pairs, outcomes by timetable
ordinal and transitions under reordering. The hypothesis predicts perfect
scores with the requested bus first; any error falsifies it. Removing the
irrelevant record changes distance and available context too. It cannot
identify a specific internal pathway. These are research probes, with no
change to what a chat user sees.
