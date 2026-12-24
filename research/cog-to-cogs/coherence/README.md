# What can the existing fabric use to stay on subject?

**The training stream contains examples of the missing choice, and MEM
already records distinctions between the options. GEN's routing rule
gives the same feedback for thousands of different outcomes at that
choice.** The evidence supports trying a different use of the existing
switches. Whether they can learn to sustain a coherent passage remains open.

[Read-only audit](audit.py) · [Measurements](results.json) ·
[Parent run](../probability/README.md) · [Reproduce](#reproduce)

## RAW — one preference in two different passages

These are actual prefixes from the original WikiText-2 validation set.
We supplied the true text up to each comma and read the probabilities
of the two continuations from the saved `single` generator.

| Row | End of prefix | Next in the text | Odds of `tracks` over `Mediterranean` |
|---:|---|---|---:|
| 4 | `clawed lobster from the eastern Atlantic Ocean ,` | `Mediterranean` | 6.857868 |
| 86 | `as a part of its maintenance responsibilities ,` | `tracks` | 6.857868 |

The absolute probabilities changed. The odds stayed the same. Both
candidates were new to both passages and neither followed a comma in
training. The prefixes used the same one of GEN's [two mixtures](../probability/README.md#tracing-the-source-of-novelty).

The frozen [document memory](../meta-plasticity/document/fabric.cpp#L70-L90)
has other information. During training `Mediterranean` occurred twice
while `European` was among the 16 most recent distinct inputs. `tracks`
never did. With `Michigan` active, the counts were zero and three.
These are totals at addresses `(earlier cue, candidate)`. The original
reader queries `(earlier cue, current input)` for what **followed**
that input. It never uses these totals to compare the two candidates.

## NODES — what the switches learn at that choice

We checked all 2,136,211 training commitments in the original stream
against the size of the corpus base and recounted the totals at all
9,499,033 document addresses. For **412,090** commitments:

1. Both the current input and next unit had occurred in earlier rows.
2. The next unit had yet to occur in the current row.
3. That adjacent pair had never occurred in earlier rows.

Every candidate satisfying these conditions gives GEN the same
[gate updates](../probability/routing.h#L179-L194) at that decision:
pass every private and positive-length offer, then take the corpus base.
The median set contained **48,092** candidates including the actual one
(range 65–76,608). The probabilities within the base can differ. The
observed unit also changes the private sequence and enters the corpus
counts at row close. It is the **immediate routing credit** that cannot
teach which of those candidates fits this subject.

Applying the original eight-word cut to the training rows placed 373,376
of these decisions in the continuation. On 361,247 of them a prompt cue
already had a recorded association with the actual next unit in **earlier
rows**, including 339,262 with a letter-containing cue. This inventories
available evidence. The GEN trainer had no input from the document table.

## REFLECT — how specific is that evidence?

We used all 35,190 positions identified in the [original validation
trace](../probability/novel.py). A unit can be text, punctuation, a
newline or the empty string. At each position, keep every known unit
absent from the true prefix that never followed the current input in
training. Use the distinct known prompt units as cues, excluding the
current input. A cue was associated with the reference at 34,373
positions, but a median of 66,546.5 candidates had *some* association.

For each set of features, count how many eligible candidates have
exactly the reference's values, including the reference itself. Zero
counts matter. The base count is the number of distinct training
predecessors. This comparison omits the spelling distribution.

| Features compared | Median sharing the values | Positions with just the reference / 35,190 |
|---|---:|---:|
| Eligibility alone | 76,493 | 0 |
| One present/absent bit per prompt cue | 1,186 | 108 |
| GEN base count | 82 | 6,675 |
| MEM counts for letter-containing cues | 1 | 19,405 |
| MEM counts for all prompt cues | 1 | 24,840 |
| GEN base count and all prompt cue counts | 1 | 27,539 |

**Uniqueness is retrospective.** Many candidates can each have a unique
set of counts. Nothing tells the reader which set to seek. Even word
frequency can distinguish candidates without revealing anything about
their relevance.

### Are the associations ever backwards?

Pair positions from different rows with the same current input and base
mixture, different reference units and both candidates eligible in both
rows. For each prompt, examine cues absent from the other prompt that
are associated with exactly one candidate. Count a direction only when
both sides have such cues and all of them point consistently.

* **36,348** pairs pointed to each passage's own continuation.
* **16,617** pointed to the opposite continuations. In rows 4 and
  1,903 after `only`, `European` linked to `William` while `home` and
  `start` linked to `becoming`. The actual words were the reverse.
* **670,769** gave mixed, one-sided or no such evidence.

The examples are the first pair in row/position order in each direction
after the opening unit. The 723,734 pairs reuse 27,220 positions. These
are overlapping diagnostics on previously examined data.

### What reached free generation?

After the first output, consider only units new to the whole sequence.
Private copying cannot introduce one. A corpus match reaches into the
prompt if its length exceeds the number of units emitted so far.

| `single-handoff` seed | New units after opening | Drawn from a match reaching into the prompt | Match wholly in generated text | Corpus base | Spelling |
|---:|---:|---:|---:|---:|---:|
| 1 | 150,308 | 1,293 | 106,481 | 37,450 | 5,084 |
| 2 | 148,362 | 1,298 | 105,026 | 36,867 | 5,171 |
| 3 | 152,376 | 1,364 | 108,045 | 37,813 | 5,154 |
| 4 | 153,857 | 1,282 | 109,080 | 38,157 | 5,338 |

On seed 1, 875 of those 1,293 draws came at output position two.
Earlier outputs, private repeats, gate decisions and the draw stream
can still carry prompt influence indirectly. With the true prefixes,
only 769 of 118,855 later introductions had *any* matching corpus
address spanning the prompt that supported the reference.

Novel adjacency explains only part of the problem. Of MEM's 1,410
opening mismatches, 882 references followed an **observed** pair,
465 an unseen pair of known units and 63 required an unknown spelling.
Different wording can be coherent; these are literal mismatches.

## SYNTHESIZE — what is ready?

The [attention circuit](../consequences/attention/README.md) learned
when evidence should change a forecast. [Delayed writes](../consequences/attention/consolidation/README.md)
let it credit observations that were still absent from long-term memory.
The [separated generator](../probability/README.md) sampled alternatives
and ended naturally in all 7,572 corrected handoff runs. These mechanisms
exist in separate host simulations of the switches.

The next question is whether GEN can learn **which candidate** an
observed cue favors, given what it has already said. Keep MEM on external
observations. GEN can retain a fixed copy of the prompt separately from
its evolving continuation. During training, the fabric would have to
commit candidate preferences before revelation and credit them from
the actual next observation. Restoring repeated MEM overrides would
restore a [known failure mode](../meta-plasticity/document/rails/README.md).

Even correct topic words can attach to the wrong subject. The [earlier
language fabric](../language/README.md#4-the-information-in-one-sentence)
failed all 16 trials where the controlling noun was in the middle. Keeping
roles, claims and the purpose of a passage consistent through END remains
unproven. No human coherence score was collected.

## Reproduce

Use the original [pinned data and archived runs](../REPRODUCE.md) under
their original directory names. From the repository root, supply a fresh
output path:

```sh
B=build/cog-to-cogs
"$B/wikitext2/env/bin/python" -IB research/cog-to-cogs/coherence/audit.py \
  "$B" "$B/coherence-replay.json"
cmp "$B/coherence-replay.json" research/cog-to-cogs/coherence/results.json
```

The audit verifies the parent recordings and seals, reads training and
validation only, and checks the sampled openings, emissions and matched
example probabilities. The optional first MEM forecast is counted only
when the recorded source is MEM. There was no fitting, new generation,
change to evaluation, or production change.
