# Reading changed departures in ordinary chat

> Bus 104 had 18:24 replaced by 19:24. When does bus 104 leave now?

The answer is **19:24**. In this construction the new time is second.
In “Bus 104 departs at 19:24 and no longer leaves at 18:24” it comes
first. Moltar takes the clock from the current notice. An earlier
assistant reply cannot establish a departure.

## What runs

Both `moltar-agent` and `moltar-server` call the same
[native reader](../../memory/departure.h). It checks one departure
question after chat has selected whole sources. The
[API description](../../../ARCHITECTURE.md#departure-recovery)
specifies the question, evidence limits, response labels and opt-out.

The [exporter](export.py) compiles the frozen [P1](../adaptation/experience/recovery/README.md)
records into a [small table](../../memory/departure_forms.h). It checks
that the 24 text signatures are distinct and stops if a verified lesson
disagrees with a proposed position. A production installation needs
neither Python nor a second model.

* **Four withdrawal forms.** Exclude the clock that “no longer” modifies.
  In the first P1 experiment the model repeatedly endorsed a withdrawn
  clock, even when synthetic substitutions agreed.
* **Ten forms with verified examples.** Require six other distinct clock
  pairs with unanimous current positions. Eight forms have 16 such pairs.
  Two have exactly six. On those two, matching an original teaching pair
  in either order removes one vote and forces a separate check.
* **Cached votes.** For the remaining ten forms, or after that exclusion,
  require six of seven synthetic substitutions to agree on a position.
  Remove probes sharing the requested bus or unordered clock pair.
  These votes came from the earlier BF16 LFM2.5-350M experiments. They
  record model consistency and can share a systematic error.

This combines P1's direct decisions with its simpler cached-vote control.
For example, the live research engine withheld “Bus 104 has shifted
from 18:24 to 19:24.” The compiled rule can answer because the seven
substitutions agreed on the second position. The original refusal stays
in the [research grade](../adaptation/experience/recovery/RESULTS.md).
Production uses no BF16 activations, live clock rescoring or automatic
learning from chat. The pinned LFM2-350M Q4_0 weights are unchanged.

The model still finishes the ordinary prompt. On a handled turn only the
reader's answer is sent and stored. This preserves the existing error
handling while delaying the first visible text. `--no-departure-recovery`
restores the original output. A clock instruction accepts `UNKNOWN`,
`CONFLICT` and `ABSTAIN` when a time cannot be established.

## Host result

The [protocol](PROTOCOL.md), [inputs and sources](freeze.jsonl) were
fixed before receiving Q4_0 replies. The test ran on an Apple M4 with
two CPU threads, greedy sampling, a 3,072-token window and the pinned
[llama.cpp revision](https://github.com/ggml-org/llama.cpp/tree/2cce9fddb7064da34bf69a8539cebd8032713011).
The 72 revisions use fresh buses and times in known constructions.
Each request includes another bus. In each group of three, one edit
changes only the distractor and another exchanges the target times.

| Check | Generated reply, recovery off | C reader alone | Default HTTP delivery |
|---|---:|---:|---:|
| Entire reply exactly `HH:MM` as requested | 0/72 | 72/72 | 72/72 |
| Both orders correct, same exact criterion | 0/24 | 24/24 | 24/24 |
| All three correct | 0/24 | 24/24 | 24/24 |
| Last printed clock matched, exploratory | 22/72 | 72/72 | 72/72 |

**Zero exact matches does not mean every draft got the time wrong.**
Eleven drafts contained one correct clock with extra text. Ten refused
without printing a clock. The other 51 gave a wrong clock or printed
several, including repetitions. As a looser check after collection,
40 drafts ended on a wrong clock and 22 on the right one; five of 24
reversals ended correctly both ways. A correct last clock can still
follow an incorrect explanation. For example, in the first request
the draft began with the correct `20:33`, then added an unrelated
departure and concluded `21:03`. The reader returned `20:33`.

Of the 72 delivered times, 30 used verified roles, 30 cached votes and
12 explicit withdrawals. The reader made no mistakes or deferrals on
these 72, and delivery preserved all 72. The gain is in selecting and
delivering a value within this grammar. The result provides no evidence
of better general reasoning by the model.

**Costs at the boundary.** The reader and default chat matched all 12
control decisions: two literal times, one missing bus, one conflict and
eight refusals. These are policy checks, separate from time accuracy.
The original drafts gave both literal times correctly, invented a time
for the missing bus and picked one side of the conflict. They gave times
on all eight refusals. In particular the reader withheld two usable
answers with repeated or corroborating reports, a correctly qualified
school-day answer and a correct final time for “the earlier of” after a
misleading explanation. It also kept a cancelled departure out of the
reply. In four bypass cases the original text was unchanged, including
an invented fare on a question requesting both time and price.

## Timing and repeat

The [first run](interrupted.jsonl) stopped after 55 complete cases
when a reused connection reset. The server closes idle connections
after five seconds. The [repeat](repeat.py) closed each connection
after the JSON and stream pair. It reran every case with the same
inputs and scoring. All 55 earlier records agreed apart from timing.
The pre-integration server built at `98931ff` also matched the
opt-out text and prompt lengths on those 55. The [complete record](host.jsonl)
contains both settings on all 88 cases. All 352 HTTP requests
completed, and each stream agreed with its JSON reply.

| Median across 72 revisions (ms) | First parsed stream text | Complete stream | Complete JSON |
|---|---:|---:|---:|
| Recovery off | 190.69 | 487.46 | 459.85 |
| Default | 473.41 | 473.44 | 474.00 |

The first visible answer waits for the whole draft on handled turns.
These loopback times include client parsing. Other tests ran concurrently;
small completion-time differences are descriptive. No phone timing or
deployment is claimed here.

## What changed during delivery

The existing [test observer](../verification/observer.c) recorded every
prompt and sampled ID through the end token on six requests, once per
HTTP endpoint and setting. The [12 paired traces](trace.jsonl) matched
with recovery enabled and disabled. They include the four ways to
select a time, a cancellation and an unrelated question. The reader
requires no additional generated tokens.

In this small [timing check](audit.py), median process launch to the
listening message ranged from 226 to 247 ms across settings and endpoints.
Median time outside native execution ranged from 1.06 to 1.57 ms
(client completion minus native turn, adding back time in the stream
callback). The reader alone averaged 2.75 µs per request over 72,000
inline requests including process launch, pipe I/O and formatting.
This measures throughput in a batch. The model still accounts for
most of the wait.

## Reproduce

From the repository root, `make check` includes the reader regression.
The [replay](check_reader.py) compares the compiled reader against
4,032 exposed revisions and 1,792 structural controls. An additional
2,880 requests reuse training or calibration values to test the
independence checks. These are regression cases.

With both [pinned checkpoints](../../../README.md#checkpoints) available,
`make check-model` also exercises CLI, HTTP, saved conversations and
native ColBERT retrieval. It checks a user statement paired with a wrong
assistant answer, omissions from history, a sixth indexed passage, a
failed decode and an interrupted write. The [browser test](../../../README.md#real-model-tests)
checks the actual rendered reply.

```sh
S=research/cog-to-cogs/departures
python3 -IBS "$S/repeat.py"
python3 -IBS "$S/audit.py"
```

For a new host run at the frozen source revision, build the frontends
and test tools first. Use fresh output paths:

```sh
make host
work=$(mktemp -d)
make -C research/memory ./test_departure
make -C research/memory -f Makefile -f ../cog-to-cogs/verification/tools.mk \
    OUT="$work" "$work/verified-server"
python3 -IBS "$S/repeat.py" --collect data "$work/host.jsonl"
python3 -IBS "$S/audit.py" --collect data "$work/verified-server" "$work/trace.jsonl"
```
