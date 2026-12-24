# Changing which pulses can write

The [nine-site switch board](../../../archive/research/ca_routing/README.md)
can have the same four answers and respond differently to the same later
input. For example, states 32 and 48 both answer zero on every ordinary
read. Apply `00` with the late input at tick 6. State 32 now computes AND.
State 48 still returns zero.

The [feedback sequence](control.py) toggles this susceptibility while
restoring all four answers **at the end**. A second invocation restores
every orientation. This held on all 16 states reachable from blank under
the twelve original frames. The state can temporarily change operation
during the transaction. The physical schedule is supplied. The answers
that drive its conditional pulses come from the board itself.

* The four operations in the early-pulse cycle are `0001`, `0000`, `0010`,
  `0011` in input order `00,10,01,11`. A late pulse exchanges adjacent
  pairs of operations if the center switch is clear. The other orientation
  preserves the operation. This describes eight distinguishable modes.
* The controller has 48 timed copies, 48 fixed launches and 192 ticks on
  nine sites. With the copies removed, 8 of the 16 starting states pass.
  Exhaustive closure under the twelve frame types gives 512 distinct
  fixed sequence maps. None works on more than eight states. This bound
  is specific to that frame alphabet.

Reproduce from the repository root:

```sh
python3.12 -IBS research/cog-to-cogs/write-control/control.py
```

The [receipt](measurement.json) and source are byte copies of the initial
run in `build/cog-to-cogs/write-control/`. The script's original invocation
uses that directory. The tracked copy works directly from this directory.
