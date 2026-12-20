# Red team: contracts and rejection criteria

[Dependencies](ca_redteam_nodes.md) · [Results](ca_redteam_turbo.md)

**A useful saving must survive the decision deadline, the fault model and the implementation used to charge for it.**

## Decisions and storage

Compare three experiments separately:

* Under clean observations, hold the logical requests and answers fixed. Check the original calculation on every pin. A shuffled sweep preserves the exact multiset of visits. The paired interface also permits a small set of requests with zero query savings for either layout: `0F 5A A5 F0` under low-bit-first lessons, and their pin-reversed equivalents under high-bit-first lessons. These were identified from the cost law before timing. The small teaching difference still applies.
* Under a fixed target, invert exactly one of four majority bits. Keep the three samples in each group unanimous, keep every other input intact and serve all four sweeps immediately. Score definite errors against the real pin, deferrals and rejections separately. Compare against clean sessions and against a service which can tolerate an arbitrary first bad round. A later correction does not retract an answer. This attacks **composition** of two policies. The existing recovery clock never releases the first round by itself.
* The original budget allows one bad round of observations, with every other component reliable. For two observed words `a,b`, the feasible true codes are the valid members of `{a,b}`. No feasible code means the premise failed. Exactly one means the identity is forced. Two different valid members mean no deterministic identity can be guaranteed. The early `AND` tap has less information than this pair. Check it separately. Then leave the stated budget: interrupt a single copy in a clean run. Distinguish rejection, ambiguity, wrong early authorization, wrong final answer, an illegal clock and violation of the freeze. Record a replayable witness for each finding.

Check the memory claim at two levels. Record the number of different drained fields produced by the 4,096 raw sequences of a bank. Replace just the old records, then just the working switches, between training and a query sweep in separate counterfactual simulations. No intervention is permitted during an intact freeze trial.

## Timing challenge, specified before the new Android run

The [previous CPU evidence](ca_work_turbo.md#physical-results) compares generic executors on an ordered stream. In [Deep Compression, Appendix A, Table 8](https://arxiv.org/html/1510.00149v5), Titan X AlexNet FC6 sparse and dense costs were 134.8 and 541.5 µs per sample at batch one, and 94.6 and 19.8 µs at batch 64. This is a precedent for testing when a sparse advantage disappears. The operations and devices differ from this experiment.

One process, one executable, two lesson orders selected at runtime, eight instruments, 1,024 requests each. Retain both physical layouts and the conventional decoder. Use the old per-event and generic scan routines and add a fixed scan specialized to the known query clock. The new method must compute the cellular transitions. It may embed constant wire indices. It gets no live mask, target or precomputed output. Compare all answers, the entire final field per session and instrumented trace checksums and pulse totals before accepting its times.

Four workloads: the original interleaved sequence, interleaved complete sweeps shuffled afresh by block, the restricted tied stream above, and complete sequential sweeps postponed until after teaching. No hidden pin controls the selection of a query. One warm-up, 24 timed blocks. Keep the layouts adjacent; counterbalance their order and vary the order of methods, lesson orders and workloads. Report paired elapsed and thread CPU time, including all losses and ties. Evaluate the sign of the median within each order and workload. Do not pool different service streams as independent replications.

The primary challenge is the **shuffled, interleaved** event result. A nonpositive median saving for the grouped layout in either lesson order defeats transfer of the original advantage to this workload. The restricted stream tests whether grouping ensures substantial savings for all inputs. The postponed condition tests the recommendation to run events once identified: a faster specialized scan there defeats an unconditional recommendation. Timing cannot identify the exact contribution of branches, indexing, data traffic and work count separately.

Use a fresh, digest-checked build, host and sanitizer preflight, the pinned phone build, UID 2000, CPU 6, enforcing SELinux, battery below 40 °C and a 20-second process limit. No new accelerator jobs, root commands or device tuning. Keep the full output. Fail on an incomplete panel, incorrect response, state discrepancy or failed preflight. The comparison is descriptive on one device.
