# How many predictive states does the evidence require?

Local, host-simulated follow-up to [hidden consequences](../hidden-consequence/README.md).
Use the [Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md).
Keep the earlier recordings, tracked files, production, device and public
benchmark order unchanged.

## RAW

The previous learner assumed three states would suffice. The periodic
teachers `001` and `0010` agreed on all 340 training words and required
opposite answers on `00000`. Without a supplied target size, what forces
an additional memory distinction? Does the new distinction repair the
transition, and can a learner know when to stop looking?

## NODES

Distinguish the least number of states consistent with the evidence,
the true number needed for every possible continuation, the learned
transitions, the number of physically available sites, and the evidence
needed to certify completion. Hidden states with identical consequences
count as a single predictive state. Prediction is deterministic with a
binary output including a zero at reset. Evidence is all final outputs
for all words through a growing depth, in length then port order.

## REFLECT

There is a direct lower bound. Two histories cannot share a state if the
same continuation produced different answers within the evidence. To
certify a minimum, exhibit such a witness for every pair of selected
histories and a machine of that size fitting every observation.

Use a fixed local comparison replicated once per pair of observed words.
Latch a difference when their own outputs differ or when the corresponding
children already differ. Route each word to the first earlier compatible
word; activate its own state if no such word exists. A state routes port x
through the row for its representative followed by x. Unobserved leaf
transitions provisionally return to reset. Test the candidate even when
ambiguous. Neither that default nor a stable count is a guarantee.

The learner receives only new labels in the fixed presentation order.
No teacher size, examples of correct states, distinguishing suffixes,
target transitions, equality oracle, correctness flag or stopping decision
is supplied. Memory for earlier evidence and differences persists. Budget
space by the observed history tree, with one potential slot per history;
measure the resulting quadratic cost. No claim of expanding physical
hardware. Host responsibilities are presentation, clocking, simulation,
reading outputs, interventions and grading. Supply the learning algorithm.

## SYNTHESIZE — freeze before inference

* **Binary census.** Enumerate every four-state transition table on two
  inputs with reset output 0 and arbitrary remaining outputs. Deduplicate
  by reachable behavior, including smaller machines. Feed each behavior
  from blank, layer by layer through depth 6. Run the same comparison
  with the child-to-parent signals cut throughout. Measure exact fits on
  every finite word by reachable product traversal, counts correct but
  behavior wrong, and the fate of stopping at the first unchanged count
  after a layer. Grade all unseen length-seven words at the end. Tasks
  share a curriculum. The census size bound belongs to the grader.
* **Historical transfer.** Use all 585 earlier teachers and both periodic
  teachers with each of the four ports serving as advance and all other
  ports as hold. Give all four-port tasks five layers. Compare the two
  original periodic cases through layer 4, on `00000` before feedback,
  and after layer 5. Check the other assignments separately.
* **Beyond the census.** Same two-port machinery through depth 10 for
  a constant-zero teacher, threshold teachers switching permanently
  after 1 through 11 occurrences of port 0, and teachers reporting the
  kth most recent bit (zero padding, k = 1 through 6). Score all tasks
  at every layer, including insufficient-evidence failures. Compare the
  constant with threshold 11 through depth 10 and on the next all-zero
  word. Never stop or change the training schedule based on a score.
* **Causality.** At depth 8 the eighth-occurrence teacher has just one
  positive lesson. Repeat from blank suppressing that label, cutting all
  returns from children, or cutting only the positive branch's difference
  signal for the pair `00000000`, `0000000` to their parents. Score each
  against the truthful observations. Measure selected states, reachable
  states, changed pair decisions and the response to `00000000`. Preserve
  inconsistent controls; do not repair them externally.
* **Verification.** For every clean fit require one selected destination
  per history, no lost selected states, valid transitions, all states
  reachable, exact agreement with all evidence, and pairwise distinctions
  verified directly from observed continuations. Record the earliest
  counterexample to full equivalence. Exercise the archived cellular
  simulator on all local gate inputs and a connected small fit and reader.
  Store deterministic records or digests, check the same comparison on
  two frozen Python binaries and audit with a separate calculation. Lock
  inputs, algorithms, controls and graders first. Preserve initial
  failures. No tuning to scores or claims of independent replication.
