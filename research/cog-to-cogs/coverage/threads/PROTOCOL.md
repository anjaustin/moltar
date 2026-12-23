# Cabin delivery on two pinned CPUs

**RAW.** In trial 2 the first 32 strict streams used three generator threads
on CPUs 6–7 and a 2,048-position context to match the old cabin control.
Their median POST took 11,944.927813 ms despite a median two generated
tokens. The other cases used two threads, a different context and
different inputs. The existing comparison cannot identify the cause.

**NODES.** Use the final partial-count build and exactly the earlier 32
indexes, seed bytes and questions. Keep context at 2,048, ColBERT at two
threads and affinity at 6–7. Run one strict stream with two generator
threads on every case. On the same four cabin cases chosen for extra
measurement in trial 2 (0, 3, 18, 25), add a three-thread strict stream.
Run three threads first on 0 and 18, two first on 3 and 25. Keep the
two strict requests adjacent. After each pair add two-thread shadow
stream and strict JSON requests. Each request has a fresh process and
the same greedy natural completion and phone checks as trial 2.

**REFLECT.** Freeze the collector, cases, order, binaries, checks and
inputs before inference. No retries to improve an answer or a time.
Compare prompt IDs, generated IDs through EOG, draft, strict decision,
source IDs and V3 to the sealed trial 2 results. Report every difference.
Only compare first text on streams. Report paired strict two minus three
for first text, completion, native chat, retrieval and transport residual,
defined as completion minus native chat plus timed writes. Compare
two-thread strict with shadow on those four cases. Record the JSON
completion times separately. No new semantic grades.

**SYNTHESIZE.** Attribute a direction to the thread setting on these
four inputs only if every matched pair changes completion in that
direction and the tokens, delivered answers and V3 bytes stay fixed.
The 32 historical comparisons also change the build and time of collection.
This check cannot isolate the runtime or OS mechanism. It changes no
defaults and contributes no answers to the scored trials.
