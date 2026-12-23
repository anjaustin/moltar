# Running the checked reader

Use a private directory and a new database. This standalone research
program does not load the language model or call a server. Run from the
repository root:

```sh
S=research/cog-to-cogs/semantic
D=$(mktemp -d "${TMPDIR:-/tmp}/moltar-reading.XXXXXXXX")
make -C "$S" -f Makefile -f checked.mk OUT="$D" checked
"$D/semantic3" "$D/facts.db" <<'EOF'
{"op":"game","id":"final","base":"0","text":"Lee made a 42-yard field goal and missed a 51-yard field goal. Ali made a 31-yard field goal."}
{"op":"fees","id":"notice","base":"0","text":"The old monthly fee at Loom was $19 until yesterday. A $26 replacement was proposed but never approved."}
EOF
"$D/semantic3" "$D/facts.db" <<'EOF'
{"op":"explain","id":"final","text":"How many yards was the longest field goal?"}
{"op":"ask","id":"final","text":"How many field goals were made?"}
{"op":"inspect","id":"final"}
{"op":"ask","id":"*","text":"What is the current monthly fee at Loom?"}
{"op":"explain","id":"*","text":"What unapproved monthly fee was proposed at Loom?"}
{"op":"fees","id":"notice","base":"1","text":"The monthly fee at Loom is $23."}
{"op":"explain","id":"*","text":"What is the current monthly fee at Loom?"}
EOF
```

The game answers are “The longest field goal was 42 yards.” and `2`.
The old fee and unapproved proposal leave the current fee unknown.
After replacing the notice, the current fee is $23. The previous
notice remains on disk. Only its replacement is active. An `inspect`
request returns the current source and its facts.

## JSON Lines contract

The program writes a readiness record, then accepts one flat UTF-8 JSON
object per line. Each value is a string. It uses Moltar’s existing JSON
reader. An error produces one object with `error`. A valid `ask` or
`explain` produces two objects: the full `answer`, flushed immediately,
then metadata. `explain` renders a fixed sentence after checking the
numeric answer. Metadata includes `decision`, `op`, `subject`, `sources`,
native timings and peak resident bytes. A source is `[id,revision,indices]`;
indices are zero-based positions in `inspect.facts` at that revision.
For reproducible citations retain the inspected revision with the answer;
an older version cannot be fetched by revision number through the CLI.

* `game` or `fees`: give `id`, `text` and the last known `base` revision
  in decimal (`"0"` creates). An ID is 1–47 ASCII letters, digits, `_`
  or `-`. Its domain cannot change. A stale write returns `conflict`.
  A well-formed write whose text cannot be fully interpreted publishes
  an `incomplete` revision. A malformed frame or stale base leaves the
  database untouched.
* `ask` or `explain`: give a question as `text`. For football, supply the
  exact game `id`; one report defines the evidence. For monthly fees use
  `*` to consider all active fee sources. A single incomplete fee source
  blocks all fee questions. Unknown amount, contradictory amounts and
  unsupported input have separate `unknown`, `conflict` and `defer`
  decisions. A source conflict is different from a write error.
* `inspect`: give `id`. A fact has `[status,value,begin,end,number,name,length]`.
  Offsets are UTF-8 bytes. `begin:end` is the supporting context, `number`
  starts the digits, `name:name+length` selects a fee subject. A linked
  proposal can inherit the name of the preceding expired fee. A missed
  or interrupted kick is ineligible. For ties, cite every winner. For
  counts, totals and ranges cite every made event. First/last use narrative
  order. Equal values at different positions can be distinct plays.

See [the actual questions](panel.py) and [query grammar](reader.c).
Fee input accepts the exact sentence forms above, whole dollar amounts
through 999999 and a single case-sensitive capitalized alphabetic name.
“Until yesterday” is a linguistic status; the store does not track dates.
The game reader assumes a single completed game. It uses a finite grammar
and can approve mistakes. **Do not use these decisions to gate live chat.**

## Storage and isolation

The process holds an exclusive advisory lock on `STORE.lock` for its
lifetime. The directory must be trusted and private. Each commit writes a
complete little-endian snapshot to a fresh sibling, flushes and syncs it,
then renames it over the old path. A failed publication rolls back the
in-memory addition. No directory sync or power-loss guarantee was tested.
A crash during a write may leave a temporary sibling. The CRC detects
accidental corruption; it provides no authentication. Never accept
snapshots from untrusted parties. Text and old revisions are plaintext.

Format: four-byte `MSM1`, `MSM2` or `MSM3`, revision count, records,
CRC32 of all preceding bytes. One record has a 48-byte padded ID,
five 32-bit fields (domain, revision, text size, fact count, incomplete),
28 bytes per fact, then the source bytes. The CLI checks the requested
version and bounds on load. There is no automatic migration. Reingest
authoritative text into a new file after changing the grammar. Store
limits: 512 revisions total, 64 facts per revision and 16,383 source
bytes per record. Publishing rewrites all history. The process reads
the snapshot once at startup and does not run extraction during queries.
