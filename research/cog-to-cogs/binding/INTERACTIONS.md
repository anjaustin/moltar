# Which reads need to change together?

**RAW.** In the [receiver experiment](RECEIVERS.md), substituting the
route keys for both heads changed 13 of 64 complete answers on the
first panel and 29 of 100 on the later one. For eight and twelve of
those changes respectively, the prompt-only and decoder-only arms
both gave the original text. The experiment separated three uses of
a name by head 2, but did not include every combination.

**NODES.** Complete the factorial experiment on the same inputs with
the same binaries. The four disjoint sets of reads are:

1. Head 2, both timetable labels (bit 1).
2. Head 2, requested bus letter in the question (bit 4).
3. Head 2, generated subject input as previously defined (bit 32).
4. All other reads by these two heads (bits summing to 218).

Use the nine available subsets unchanged. Measure the seven missing
ones (33, 36, 37, 218, 219, 222, 250), the two reference endpoints and
empty and full controls. Repeat the first pair of each set in the
sanitizer build. Freeze current and prior source and record identities,
all inputs, the treatment order and scorer before inference.

**REFLECT.** Require the 656 repeated rows to agree in every recorded
field with the earlier controls. Require exact native reconstruction of
both decoder heads before each partial substitution. Check every sample
through natural EOG. Compare all 16 outputs per direction with both
endpoints. Report full text transfers, disruption of invariant texts
and whole-answer factual correctness separately. In particular test
whether exchanging the three name reads alone reproduces every change
without disrupting invariants, and whether excluding those three is
sufficient to restore the original answer. A failure on either panel
rejects the corresponding claim.

**SYNTHESIZE.** For each changed direction, find all inclusion-minimal
subsets giving the full changed answer. Count the least number of groups
needed, and cases where adding information loses an earlier match.
For prompts with **identical prefixes through the input preceding the
choice in all 16 runs**, express the final first-clock-minus-second-clock
logit gap as a sum of subset effects. Compute each effect by subtracting
all strict subset effects from the observed gap. Using exact rational
arithmetic, compare the sign at each truncation order with the full
exchange and require exact reconstruction on all subsets. This measures
interactions at the output, including later recomputation. It does not
identify a unique path, an internal multiplication of features or an
answer correction. No chat changes or new device run.
