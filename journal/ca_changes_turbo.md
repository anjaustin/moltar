# Evidence for the change description

19 December 2026. CPU only, Python 3.9.6 and Lean 4.23.0. From the repository root:

```sh
python3 -B -S research/ca_routing/test_changes.py -v
python3 -B -S -m unittest discover -s research/ca_routing -v
lean research/ca_routing/Changes.lean
lean research/ca_routing/Routing.lean
```

The first command runs the four new tests; the second includes those four and the original 15. **19/19 passed.** Lean accepted the [seven new results](../research/ca_routing/Changes.lean#L97-L103) and all [18 existing results](../research/ca_routing/Routing.lean#L288-L305). The new proofs use at most `propext` and `Quot.sound`. Two deliberately altered versions submitted separately to Lean failed: reversing rising and falling destinations broke `signs`; ignoring incoming activity in the update broke the induction in `traces`.

## Compare each site at every tick

The [checker](../research/ca_routing/test_changes.py#L88-L142) compares two descriptions with the unchanged [pulse engine](../research/ca_routing/fabric.py#L112-L148). One computes each new switch picture from the previous two. The other processes sites in spatial order, taking unions of ordered sets and alternating exits. For each legal case the engine runs once per site with a detector at every tick there. Require identical activity including empty ticks, final switches and merger times and locations. Also require agreement on rejected injections.

| Fixture | Cases | Legal | Rejected | Legal cases with a merger |
|---|---:|---:|---:|---:|
| `2×2`: every start, all subsets of the three input sites at each of four ticks, two drain ticks | 65,536 | 27,648 | 37,888 | 8,048 |
| `3×3`: every start, four input pairs, three choices of timing | 6,144 | 6,144 | 0 | 408 |

The rejected cases placed an external activation on an occupied site. Two coincident internal arrivals are legal. The nine-site count includes repeated schedules arising from different parameter choices.

## Alter the spacing, isolate the observer

For each nine-site schedule replace each distinct `t−x−y` of its launches and detector by its position in the increasing list, starting at zero. Restore `x+y` at each site to obtain its new clock time. This preserves local order and equality. All 12 nominal launch schedules changed. The test verifies **every** site’s retimed activity against the original, as well as both descriptions against the engine.

| Detector on the altered schedule | Answers changed / 6,144 | Final fields changed / 6,144 |
|---|---:|---:|
| Move the detector with its place in the order | 0 | 0 |
| Keep the detector at the original tick 6 | 2,704 | 0 |

The moved detector depends on the schedule. This intervention tests what the routing preserves, with no claim of a faster fixed interface or tolerance to physical jitter.

## Two small counterexamples

* [One snapshot](../research/ca_routing/test_changes.py#L144-L150): after two idle ticks or two activations of the left site in a blank `2×1` row, the visible switch pictures agree. One tick later under identical silence the words are 0 and 2.
* [Equal counts and identical initial readout](../research/ca_routing/test_changes.py#L152-L163): the [six-site experiment](ca_changes_synth.md#one-tick-of-difference) begins at word 24. Its three-tick prefixes use masks `(10,0,0)` or `(8,2,0)`. The states after drain are 34 and 50, differing only at site 4. Both have the same entire occupancy record at site 5. With common suffix `(8,8,0,0)` the records at site 5 become `{2}` and `{2,6}`.

The Lean statements compare two mathematical evolutions. The finite tests connect those descriptions and the ordered-set calculation to the executable simulator. No handset or cellular hardware execution was involved.
