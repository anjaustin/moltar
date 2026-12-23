# Semantic memory: reserve the evidence first

**RAW.** Can Moltar read a report once, close the process and answer
different questions about the saved events? Use Dua et al., [DROP,
NAACL 2019](https://aclanthology.org/N19-1246/) ([download](https://s3-us-west-2.amazonaws.com/allennlp/datasets/drop/drop_dataset.zip),
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)).
Keep the data external. The questions and game reports are human
language. The yard changes and extra probes are ours.

Before writing the reader, inspect training examples only in the first
300 records in file order. We looked at aggregate counts and formats on
the other splits to establish feasibility. Exclude those 300 paragraphs
and all development paragraphs from training-panel selection. In each
split, take 50 distinct (paragraph, question) inputs by digest. Reserve
both panels now and run the same frozen code on both. No replacement,
tuning or dropping outliers after exposure. Report shared question
wording and the number of unique paragraphs separately.

The primary scope is game-wide longest/shortest field goal length.
Require at least two distinct two-digit distances, each literal mention
of “field goal” in the form “NN-yard field goal” or “NN yard field goal”.
Do not select on an answer, model output or agreement. Change every such
distance by one yard, keeping other numbers fixed. Use the same question;
the supplied numeric target must increase by one. Treat nonnumeric or
ambiguous annotations as audit items. Count any match to a supplied
numeric answer and separately the first annotation. No substring credit.
Keep a separate, much wider test: every development question mentioning
“field goal” in the NFL subset, with no paragraph or wording exclusions.

**NODES.** Freeze the structured calculations, source and question
interpretations, graders, binaries and checkpoint before running the
panels. Establish a ceiling by giving the calculation component explicit
distance lists and operations. Check extraction against the reserved
byte spans and interpretation against the intended operator. Independently
recompute each result and supporting positions using the source. Keep
repeated events and irrelevant numbers. Measure the original frozen model
on the same primary questions and complete passages, with a numeric answer
instruction, greedy CPU decoding and natural EOG. Score full responses
and count lost correct answers. Record disagreements without changing
the supplied annotations. No model or sampler changes.

**REFLECT.** For each unique original report test minimum, maximum,
first, last, count, sum and range on the same saved reading. Rotate the
distances among the events, leaving their multiset alone, and check all
seven operations again. Also test a different domain: current, expired
and unapproved monthly fees, multiple subjects, conflicting sources,
explicit source revisions, unknowns, rejection of incomplete input,
storage corruption and interrupted and competing updates. Never let an
unrecognized correction leave an old answer silently in effect.

**SYNTHESIZE.** Require 100/100 including 50/50 pairs, zero unsupported
answers and zero lost correct answers per panel. Report deferrals as
misses; distinguish source checks from agreement with labels. Results
on the wider questions stand separately. Measure storage, memory, read,
reload, first text, completion and client residual on host and physical
Motorola. Use a private, verified directory on the handset as UID 2000.
Keep these experiments separate from chat, retrieval, sessions and
production defaults. Never extrapolate from this grammar to general
English or equate automatic checks with independent human review.
