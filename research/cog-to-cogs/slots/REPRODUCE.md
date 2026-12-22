# Reproduce the slot experiment

The [protocol](PROTOCOL.md) and `run.py` were frozen after checking tokenization and before these 384 replays. This addendum leaves the [earlier evidence](../bedrock/REPRODUCE.md) unchanged. It uses that evidence as a control.

**Model-free check.** From the local checkout with `build/cog-to-cogs/{bedrock,slots}` present, or after extracting `bedrock-evidence.zip` and `slots-evidence.zip` into the same new directory and entering `moltar-bedrock/`, run:

```bash
S=research/cog-to-cogs/slots
R=build/cog-to-cogs/slots
python3 -IB "$S/run.py" replay "$R"
python3 -IB "$S/verify.py"
python3 -IB -m unittest discover -s "$S"
```

Check the adjacent SHA-256 files before extraction. The parent archive SHA-256 is `c9b51a6ba8d1758f91a15b5cbb0fc9edc0b19db96cf94335ae10a000fab3e3e8`. The slot freeze SHA-256 is `a9480cdd3d9b2d71fbbf21b09b84bf536d865522fb7ee11aae0261bf5e160563`.

The [second reader](verify.py) checks the parent and new input hashes, reconstructs every prefix, sorts the vocabulary for each row, verifies all four ranks, checks the two source scores against the recorded scalar products and recounts the comparisons. The full scalar rerun requires the pinned weights.

Observation hashes: `7dfa702bfa906dd3f821834f02271bbfca563947fc42c589d268251c4e47f109` for the file manifest, `df21555141fe3b3f3f3544e5f5c0e46c27c18a44315f1632b39fe1eeacb34266` for the ledger. The [tests](test_slots.py) include controls for literal repetition, avoidance and choosing only from the source. They check the exceptional date switch and the breakdown by which name remained.

**Native repeat.** In a Moltar checkout, follow the [parent build](../bedrock/REPRODUCE.md#repeat-inference-in-a-fresh-lab) through `make`, retaining `LAB`. Then set `S=research/cog-to-cogs/slots` and `R=build/cog-to-cogs/slots` again. Run `python3 -IB "$S/repeat.py" "$R" "$LAB"` to replay the same inputs in reverse order, compare all array bytes, and check the scalar projection again. This command accepts a fresh build at the pinned revision. It reports the library digest match count and requires numerical identity.

The initial recording used `python3 -IB "$S/run.py" freeze "$R" --lab "$LAB"` followed by the same invocation with `collect` in place of `freeze`. Those commands need the exact parent binaries, parent archive and initially absent output directory. Rerunning on the saved data never requires an overwrite.

In [the ledger](slots.jsonl), `case` is a zero-based index in [the earlier answers](../bedrock/observed/binding.jsonl). `bits` describe the source date, assignment, order of assignments and order of passages. `odd` means odd dates were named first **in the prefix**. `x` and `y` are the first and second languages in that prefix. `control` identifies a matching row of the older 225 replays when present. `lead` is the highest score minus the second highest over the entire vocabulary. `ranks` are one-based. All the values describe a single next token after supplied history.
