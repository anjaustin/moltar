# Host check before enabling departure recovery

Compare the same native server with and without `--no-departure-recovery`
and the C reader alone. Use the pinned LFM2-350M Q4_0, two threads,
greedy sampling and the default context. Each inline request stands
alone, with no history or retrieval. Keep retrieval, session and failure
checks separate in `test_chat.c` and `test_chat.py`.

The [panel](host.py) uses fresh route numbers and clock values outside
the P0 and P1 panels, lessons and probes. The 24 constructions are known.
The key comes from the assignment generator, independently of the exported
table. For each construction, change a distractor, then exchange the two
target clocks relative to the original. Ask for just `HH:MM`.

* Score all 72 complete replies exactly. A wrong time, extra words,
  refusal, missing reply or error fails a supported case. Report how
  often the only clock in a longer reply is correct separately. Report
  both sides of each reversal and all three cases together.
* Check 12 controls separately: exact literal times, `UNKNOWN` for a
  missing route, `CONFLICT` for contradictory literal times and `ABSTAIN`
  for unsafe evidence. These are reader decisions; a model offered only
  a clock instruction need not know these status names. Inspect any
  useful information lost on refusals.
* Four other requests must bypass recovery, with identical whole replies.
  Check every JSON response against the concatenated stream and its
  terminal result. Preserve the prompt length, empty source lists,
  natural stop and storage status. Report parsed first text, complete
  stream and complete JSON separately. This is a loopback host check.
* Reject any reader or default error in these checks, any regression,
  or no improvement on the 72 time requests. Do not count a qualified
  refusal as a correct time. Keep archived research grades separate.

Freeze the inputs, scoring, generated table and runtime sources before
collecting the first model response. This check makes no claim about
unfamiliar constructions, free generation improvements or handset costs.
