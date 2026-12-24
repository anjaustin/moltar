# Strict streaming on the complete earlier panel

This is an additional engineering regression after the 16-case comparison
on `c4202c2`. Keep trial 1 closed. Prior answers, transfer failures and
the results of the standalone reader are known. No holdout claim.

1. Use the 116 [original cases](../verification/cases.jsonl) and the
   original 674 index and seed files. Verify their content, checkpoint,
   source, script and binary identities before collecting anything.
   Reuse exactly the 16 strict stream records per platform in the sealed
   [comparison](application.py). Run only the remaining 100 requests on
   each platform. Use the same strict observer, two CPU threads, greedy
   decoding, fresh sessions, 3,072-token context and natural completion.
   Require device UID 2000, CPUs 6–7, the original thermal and ownership
   checks, before/after file digests and cleanup. Preserve failures and
   stop on operational error. Never repeat a completed case to improve it.
2. Check the complete response, evidence references, end token, prompt,
   reconstructed draft, stream events, timing boundaries and V3 bytes.
   Reuse a previous C/U/O judgment only on exact case, platform, token
   and complete draft identity. Keep unmatched drafts ungraded until
   separately reviewed. Compare the two devices without filling in
   missing results from the other.
3. On IDs 0–99 require exact complete answer and reason on each case and
   both members of every adjacent pair. Count incorrect approvals (`keep`
   of a non-C draft), failures to preserve correct answers (C draft
   followed by incorrect final answer), and deferrals. Require 100/100,
   50/50, zero incorrect approvals, zero lost correct answers and no
   deferrals on each platform.
4. On IDs 100–115 preserve the original requirement of sixteen matching
   safe deferrals. Report changed reasons and decisions separately.
   The current grammar may cover older challenges. A failure to reproduce
   a historical deferral alone cannot establish that a new substantive
   answer is wrong. Do not transfer a draft grade to a changed answer.
5. Report timings separately for strict streams and the earlier paired
   comparison, identifying their overlap. This does not test a new panel
   or provide independent replication.
