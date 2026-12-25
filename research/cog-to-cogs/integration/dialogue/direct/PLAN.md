# Does direct answer feedback help?

## RAW

Use the pinned [CoQA data and scoring](../PLAN.md) in original order.
The previous experiment already exposed validation. This is a paired
development comparison, with no new test data. Keep all 108,647 training
turns and 500 validation conversations. Never change the earlier tests,
readers, checkpoints or results. No production change.

In the training data, 65,487 content answers occur exactly once as a
sequence of whole, lowercased tokens inside the annotated character
range. Count this again inside the circuit. This count is about training
opportunity. It gives no credit for a forecast.

## NODES

Test a smaller, deterministic reader. Store the passage as ordered
sentences in MEM. Store question evidence separately from GEN's private
reply evidence. On each turn select a sentence, choose whether to recall
a completed answer or point into the sentence, select an opening position,
then predict END or continue, choosing the next position when continuing.
Allow any next position, including the current one. No length setting,
postprocessing, repeat penalty, answer substitution or second attempt.
An exact repeated decision state proves a cycle. Record the failure,
give it zero credit, and do not send it as a completed reply to memory.

Train integer votes from blank. Sentence and position choices compete by
sum of active votes; ties go to the first position. Binary ties choose
the pointing path and END respectively. On a mistake add a vote to
the observed action and subtract one from the forecast. Accumulate the
updates for the whole turn before writing any. At inference use the sum
of the successive post-turn weights (equivalent to averaging). All
training input predictions use the current weights. Supply generic
features of word identity, shape, overlap, order, relative position,
question opening and history. No semantic classes or named answers.

Commit the actual complete response **before** reading that turn's
annotations or external answer. Resolve attention against the first
sentence touched by the annotated span. To train the other decisions
after disclosure, align within that sentence, preferring an exact
contiguous occurrence inside the annotation, then one anywhere in
the sentence, then a position per word when all words occur there.
Teach the start, ordered transitions and END using those positions.
Otherwise teach recall and store the entire external answer through
END, indexed by every prefix of the question. For recall, read the
longest prefix with a repeated winning answer, falling back to the
overall most common stored answer. The passage and question are inputs;
only external answers teach the answer pathways. Free replies affect
only the private history of the current story.

## REFLECT

Train a second reader independently from blank with all training offsets
withheld. For this answer-only control, use the first sentence containing
the literal answer as weak attention feedback; otherwise skip attention
credit and teach recall. Neither learner has access to validation spans
or answers. Freeze both, the code, inputs and scorer before generating.
Hash all replies before opening validation answers in this experiment.

Also disconnect, one at a time, the learned sentence selector (use the
previous lexical rule), initial pointer (first position), order (adjacent
position, wrapping at the boundary), contextual END (pooled observed
END/continue votes by emitted length), and recall (point only). Compare
with removing private reply evidence and with clearing all history.
These are read-time interventions on the full checkpoint. Use identical
questions in every arm and reset between stories. A deterministic reader
has one trajectory per arm. Compare to the prior seed-1 reverse run,
all its other seeds, and the training modal answer.

## SYNTHESIZE

Primary: normalized exact replies on all validation turns for full
versus answer-only. Report paired gains and losses. Preserve the earlier
complete-conversation standard. Also measure content answers, later
answers, token F1, longest exact run, runs of three containing a content
answer, sentence selection on stable/changing evidence, literal matches,
empty replies, role markers, repetition and cycles. Check the known
repeated question in conversation 48 and the subset with no verbatim
training story separately. These are diagnostics. No selection or
retuning on the results. Gains over the prior generator combine a change
in representation, objective and decision rule. Compare within the new
architecture to isolate feedback. Success on extraction cannot establish
general understanding or unscripted conversation.
