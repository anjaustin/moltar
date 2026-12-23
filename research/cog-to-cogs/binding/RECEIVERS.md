# Which reads of a shared key change the time?

**RAW.** In the [boundary study](BOUNDARY.md), block 5 query head 2
preferred the route key with the same letter in 192/192 comparisons
on the original questions and 295/300 on the later questions. Head 3
shares its keys. Exchanging this single key head at all route positions
reproduced 9/24 and 18/38 changed answers and disrupted three and eight
unchanged ones. The exposed questions retain their previous order.

**NODES.** Compare two endpoints for each prompt: natural and boundary
arm 16 (only one of eight shared key heads changed, in block 5). Apply
the same route-key change before the native attention operation. Restore
every route position's attention output before the projection. This keeps
later writes from the route record original; check every later attention
cache for those rows. Partition changes to the two heads' outputs by
recipient:

| Bit | Prompt or generation positions |
|---:|---|
| 1 | Head 2, timetable letters at 71 and 79 |
| 2 | Head 2, other positions from 66 through 85 |
| 4 | Head 2, requested bus at 95 |
| 8 | Head 2, remaining prompt positions from 86 onward |
| 16 | Head 3, entire prompt after routes |
| 32 | Head 2, first generated token after `Bus`, or the first token if the answer starts differently |
| 64 | Head 2, all other generated inputs |
| 128 | Head 3, all generated inputs |

**REFLECT.** For mixed decoder runs recompute both reads on the actual
generated prefix using the CPU dot product and rounded half accumulator.
Require an exact reconstruction of both native reads before replacing
either. Also test changing only the two route letter keys and only the
remaining route keys. Let every response finish. Include both intact
endpoints, compare to the earlier sample IDs and two decision scores,
and require empty and full controls to match all vocabulary scores at
every sample. Repeat the first pair per set under sanitizers.

**SYNTHESIZE.** Score agreement with the isolated key exchange and
agreement with the natural opposite route order separately, including
both directions and previously invariant answers. Also compare the
two-candidate margin under an unchanged prefix. Count accuracy against
the original timetable separately. A change that copies a mistake
explains behavior without improving it. These are host-only diagnostic
measurements on two exposed panels.
