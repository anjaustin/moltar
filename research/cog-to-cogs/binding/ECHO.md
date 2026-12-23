# Which mention of the requested bus matters?

**RAW.** All 64 original answers start `Bus` and the requested letter.
The letter at question position 95 and the one sampled at position 114
always agree. The earlier requested-bus comparison changed both. The
relevant numbers in the timetable are identical within each such pair.

**NODES.** Keep the external question and the two sampled tokens intact.
Save the native sequence state just before feeding back the emitted letter.
Cross two choices independently: restore the original or other question's
state, and feed the decoder the original or other emitted letter. This
second intervention simulates false feedback; it changes the decoder
input, never the recorded sample. Record every continuation through EOG.
Reconstruct natural prompt and prefix by greedy decoding. Require exact
equality of all 65,536 choice logits and suffixes for both controls with
the corresponding uninterrupted generations.

**REFLECT.** With original feedback, substitute just the other question's
cached keys and values, leaving convolution states alone. Only touch past
positions from the question subject through `Bus` (95–113), during the
first read of the emitted letter. The transplanted past remains cached.
Test each attention block alone and its complement, all six together,
the letter alone, the four following rows alone, the first five together,
and all later rows. Also test postponing the all-layer intervention until
the clock choice. No edits to the prompt, model, library or production.
Require an identical sanitizer replay of the first two questions.

**SYNTHESIZE.** Separate changed and invariant natural clock suffixes.
Count exact transfers of every token **after** the letter, both directions
jointly, disrupted invariants, and lexical deviations before the choice.
Compare score shifts only at an unchanged intervening prefix. Count the
effect of the question state at both fixed feedback levels and vice versa.
An exclusive explanation requires transfer of every changed pair with
preservation of all invariants and absence of an effect from the other
variable. Matching a donor can reproduce a factual error. No generated
prefix with fictitious feedback counts toward task accuracy.
