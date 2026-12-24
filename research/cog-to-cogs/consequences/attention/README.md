# Learning which memory to use

**42,043 correct nonblank predictions out of 213,886 (19.66%).**
Learning when to listen helped with an externally supplied history.
In free generation 502 of 1,893 responses entered exact cycles. Only one
body continuation matched, a single word followed by punctuation and
whitespace.

[Training plan](PLAN.md) · [Simulator](attention.cpp) · [Switch compiler](fit.py) ·
[Recordings and hashes](results.json) · [Replay](replay_choices.py)

## RAW — all six readouts

These runs share the same sealed checkpoint. Each used all 3,760 original
WikiText-2 raw validation rows and all original eight-word prompts. The
official test split stays reserved.

| Available readout | Correct | First emitted correct | Natural END | Cycle | Exact with END | Exact body / 1,730 |
|---|---:|---:|---:|---:|---:|---:|
| **Learned attention** | **42,043** | **441** | **1,391** | **502** | **64** | **1** |
| All three disconnected | 39,531 | 431 | 1,892 | 1 | 65 | 0 |
| Without matching | 41,041 | 433 | 1,157 | 736 | 60 | 0 |
| Without gap | 41,556 | 440 | 1,427 | 466 | 63 | 1 |
| Without working-memory binding | 41,539 | 440 | 1,494 | 399 | 69 | 1 |
| Pass every proposal | 34,263 | 325 | 825 | 1,068 | 1 | 1 |

Against all disconnected, 53,450 decisions changed: 6,270 gains, 3,758
losses, net +2,512. The gain on letter-containing targets in new body
rows was 1,767 out of 175,349. Against the [first combined learner](../README.md)
the net was +4,351. The matching proposals and competition rules changed
between those architectures. The disconnected comparisons here isolate
readouts of the same model.

## NODES — what learned to attend

The local and gap forecasts were committed before their respective
training targets arrived. Replay those commitments, rebuild the observation
bank from blank, and offer three kinds of information in turn:

1. At successively more specific addresses, what most often followed the
   matching history? Start at two inputs, including unanimous addresses.
2. What did an earlier input prepare for this later probe across a gap?
3. Did the same sequence occur earlier in this row? The working-memory
   binding proposes what followed its longest earlier match. The most
   recent match wins ties. Both the earlier match and its answer must
   have been observed. Unknown inputs cannot match each other.

Each contest sends its evidence to two shared addresses. The broader
one records the stage, relative support for both answers at the relevant
history and at the last input, whether either has been observed in the
current row, and whether the context is unanimous or extends beyond a
single input. The more specific address also receives the binary widths
of support counts, total visits, context depth and binding length.
Neither address contains a word ID. For the latter two stages, use the
longest available history supporting either proposal.

Only a decisive observed outcome gives a side credit. Use the more
specific preference if it would retain a strict lead after one contrary
result. Otherwise apply the same rule to the broader address. The
incumbent survives unresolved disputes. The current outcome arrives
after every comparison has been recorded. No generated symbol enters
the observed prefix, its forecasts or any training register.

The host runs a sparse simulation. The switches implement comparison,
count writes, preference selection and routing. The supplied circuit
includes the alternatives, their order, evidence fields, address format
and fallback rule. The host supplies storage, index traversal, scheduling
and cycle detection. Training wrote 15,971 credit addresses from
2,342,424 contests, of which 498,022 were decisive. This additional pass
over 2,136,211 training events took 11.858717167 seconds, with peak
resident size 795,410,432 bytes. Credit occupies 255,544 bytes in addition
to the parent state and observed counts.

## REFLECT — did an earlier distinction matter?

| Effect of enabling one input with the other two active | Gains | Losses | Net |
|---|---:|---:|---:|
| Matching | 3,128 | 2,126 | +1,002 |
| Gap | 2,022 | 1,535 | +487 |
| Working-memory binding | 901 | 397 | +504 |

These effects interact. In the actual order of decisions, matching
changed the running total by +1,426, gap by +582 and binding by +504.
The gap stage changed 4,923 decisions using a source outside the local
87-input reach: 438 gains and 327 losses before binding.

The prior examples give both sides of the result:

* At row 159, `of Historic` had 24 visits, all supporting `Places`.
  The specific credit for comparable disputes favored the incumbent 63–1.
  The learner correctly rejected `Site`.
* At row 203 it also rejected `Orleans` after `New` despite the earlier
  `Mississippi`. The more specific credit favored the incumbent 9–5.
  This lost a previously correct answer.
* Matching recovered `come to the conclusion` and `due to the fact`.
  The binding stage then replaced `fact` with `tribe`. Credit at the
  specific address favored that replacement 33–21, overriding broader
  support of 4,622–1,329 for keeping the incumbent.

Free generation produced 153,688 units. After the first choice, 7,264
changes from the local proposal involved the prompt directly, across
1,445 responses. The sole exact body suffix was ` secretary .` followed
by newline at row 3,669. Matching replaced `first` with `secretary`,
then `of` with a period. The same suffix occurred in two training rows.
The other exact suffix containing a letter or digit completed a heading
with ` basketball team =` and newline. The learner still lost the
subject: the first validation prompt about a lobster elicited wind speeds
and a hurricane classification. A natural END does not establish coherence.

## SYNTHESIZE — the timing problem

Of 63,659 nonblank disputes between working memory and the incumbent,
12,930 proposed a transition absent from the training corpus. The learner
accepted **zero**. Those proposals included 1,309 correct ones; accepting
all of them would also have discarded 1,424 correct incumbents.

During training a binding could only propose a transition after the same
row had already written it to the observation bank. Of 6,173 binding
credit addresses, zero represented a proposal absent from that bank.
At validation only the working memory updates. This left the new
transition case without any learned preference. The [separate next
clock](consolidation/README.md) isolates this timing difference.

## Reproduce

Start from the original [parent run](../README.md#reproduce) including its
archived validation receipt. The scorer checks its hash. Use a fresh
output directory; the local original is `wikitext2-attention`.

```sh
B=build/cog-to-cogs
W=research/cog-to-cogs/consequences/attention
P="$B/wikitext2/env/bin/python"
C="$B/wikitext2-consequences"
A="$B/wikitext2-attention-reproduction"
"$P" -IB "$W/fit.py" "$C" "$A/run"
"$P" -IB "$W/measure.py" "$B/wikitext2/dataset" "$C" "$B/wikitext2-plastic" "$B/wikitext2-red" "$A"
"$P" -IB "$W/replay_choices.py" "$C" "$A" "$A/replay.json"
"$P" -IB "$W/collect_attention.py" "$C" "$A" "$B/wikitext2-plastic" "$B/wikitext2-red" "$A/verified"
"$P" -IB "$W/generate.py" "$C" "$A" --prompt " Homarus gammarus , known as the European lobster" --explain
```

The Python reconstruction matched all training choices and credit records,
1,335,432 forced decisions and 11,358 free responses. It reads the raw
suffixes and checks the emitted units, END or exact cycle entry and
each proposal. It shares the investigator and data with the native run.
The local archive `build/cog-to-cogs/wikitext2-attention/verified/wikitext2-attention.zip`
has 51 entries, SHA-256 `d80d2e705187ce1ded65aa52669281dab27acb581b59d11b7e8a963e5a13c441`.
It depends on the parent archive for its training signals and common reader.
See the [parent run](../README.md#reproduce) for WikiText attribution.
