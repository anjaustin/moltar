# Do four early rows suffice for other buses and clocks?

**RAW.** After the first two convolution blocks, exchanging both
timetable labels and the next position after each reproduced the other
answer on all 32 old pairs. That mask was selected on those observations.
Freeze 25 new groups, with two orders of route labels and two orders of
timetable labels per group. Vary the two letters, two clock values,
requested bus and which field differs. Keep the original text template,
the two destinations and the tokenizer. Require exactly 113 prompt IDs.
Only positions 71 and 79 may change between the two schedules. The 100
examples and answer criteria precede new inference.

**NODES.** On host and Motorola, use the same checkpoint, two CPU
threads and unmodified backend. For each input run an intact generation,
then four more: empty, both labels, both labels and their successors,
all ten differing post-convolution rows. Change nothing after that
boundary. Verify the exact positions, prompt, empty and full controls
and natural EOG. Also run the frozen source reader with both documents.
This is a native computation test with fixed inputs, outside chat and
retrieval. Test the first group under sanitizers on host.

**REFLECT.** Count exact complete token transfer for every direction
and pair, including invariant pairs. For changed natural answers, count
both directions jointly. Independently test factual answers. Accept only
the frozen whole sentences, separating out-of-form answers from wrong
times. No correction from a later word. Summarize errors by position in
each list. No sampling limit, regrading, better-of-two choice, or rerun
of recorded groups. Require the owner-checked phone procedure, identity,
staging, configuration and cleanup receipts.

**SYNTHESIZE.** Separate exact behavior transfer from accuracy. A
successful transfer can copy an error. These data test parameters in
one template; they do not test an arbitrary language mechanism.
