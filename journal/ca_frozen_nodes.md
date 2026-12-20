# What a locked circuit must preserve

1. **Existing guarantee:** the final field agrees after a correct forecast. Check the intermediate states separately.
2. **Local rule:** each visit flips its switch and selects an exit. A site with no flips emits no signal.
3. **Observation:** a forecast that remains available while its source is silent needs an accessible copy (2).
4. **Separation:** a reader in the last column cannot reach any protected switch to its left (1, 2). Traffic from the protected switches can still reach the reader during initialization or repair.
5. **Permission:** a mismatch can be reported while the lock holds (3, 4). Authorization must expire even when the input matches.
6. **Reuse:** initialization and repair must leave the reader ready, the latch consistent with the field, and no pending traffic (3–5).
7. **Counterexamples:** disable switching globally, corrupt the external copy, or retain a grant into the next check. Test the consequence of each.

The two tradeoffs are access to the old answer while its source is silent, and the ability to revise a result while keeping contradictory evidence from revising it automatically.
