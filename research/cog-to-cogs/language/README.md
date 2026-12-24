# Can the fabric learn to generate language for an objective?

**Yes, for a small language with a measurable effect.** A blank learner
observed 100 commands and the changes they caused. Given a desired
change and no opening words, it generated **100 previously unseen
commands**, reached its learned end on each, and changed exactly the
requested lamp in all 100 trials. Moving two words next to each other
reduced success to **0/100**. On held-out technical English the same
learner completed **0/50 paragraphs**.

This is a host simulation of wired switches with sparse memory. The
learning procedure, the sensors, and a simulated listener were supplied.
The learner received bytes, record endings and, for commands, observations
of effects. It began without trained weights, vocabulary, grammar,
parts of speech or example answers at inference. There was no LFM2
inference, handset run, or change to the product.

[Plan](PLAN.md) · [Protocol](PROTOCOL.md) · [Results](results.json) ·
[English outputs](english.jsonl) · [Order follow-up](order/PLAN.md) ·
[Follow-up results](order/results.json) · [Audit and replay](AUDIT.md)

## RAW — the same request in two environments

Request: turn off the red lamp in the office. All 100 lamps are on.
The learner had seen red lamps and the office separately. No red office
command appeared in its lessons. It received the request through binary
sensors. The English description here is for the reader.

| Listener and experience | Complete generated command | Observed result |
|---|---|---|
| Ordinary mapping | `set the red lamp in my office to off` | Red office lamp off |
| Same training strings, different effects throughout | `set the violet lamp in my lounge to on` | Red office lamp off |
| Listener changed only after training | `set the red lamp in my office to off` | Nothing changed |

In the second environment the listener shifts both coordinates by three
and reverses the power setting. The new speaker learned from the changed
effects. In the third it had no observation of the change before acting.
It received one attempt. This establishes a dependence on the demonstrated
consequences. Recovery after a surprise was outside the comparison.

## NODES — what did the learner have to discover?

1. **Units.** Count which bytes occur next to each other within records.
   Choose a separator with many distinct neighbors on both sides. Assign an
   address to each different string between separators.
2. **Local possibilities.** For each current unit, count which units or END
   followed it. The most frequent successor is the default. Generation
   feeds each emitted unit back in as the new address.
3. **Memory.** Retain which units have occurred since reset. At a branch,
   learn which earlier units or effect signals have repeatedly accompanied
   only one successor. A later demonstration outcome can update all the
   transitions in that demonstration.
4. **Transfer.** When an earlier unit was absent at this branch, look for
   other cues with which it predicted the same successor elsewhere and
   never disagreed. Use their suggestion if it is unanimous. Direct
   suggestions have priority. A disagreement within the selected group
   stops the attempt.
5. **Attention.** During a command, query only goal signals associated with
   the current choice, in address order, stopping at the first yes. Cache
   replies until reset. The primary test needed 1,250 sensor reads across
   100 requests. Reading all 22 signals for each would require 2,200.
   The most expensive request used all 22.

The host implements exact addressing, register storage, sparse routing,
clocking and bookkeeping. [Switch circuits](gates.py) implement the count,
comparison, association, retention and selection operations. The
[execution details](AUDIT.md) identify the remaining host operations.
The entire system has a designed learning rule. A bare field of switches
has not been shown to discover this procedure.

## REFLECT — which distinctions actually mattered?

### 1. The goal and the form of the sentence

For each word order there were 10 colors, 10 rooms, and two power
settings. The training and test partitions each contained 50 distinct
lamps, both directions for each. All lamps began opposite the requested
state. The grader examined the entire final 100-bit room. A successful
pair required both directions. Each row below comes from a separate
condition, often using the same requests.

| Condition | Training goals replayed / 100 | New goals achieved / 100 | New pairs / 50 | Other lamp changed / 100 |
|---|---:|---:|---:|---:|
| `set the red lamp in my office to off` | 100 | 100 | 50 | 0 |
| `in my office set the red lamp to off` | 100 | 100 | 50 | 0 |
| Demonstrations in reverse order | 100 | 100 | 50 | 0 |
| Remapped throughout | 100 | 100 | 50 | 0 |
| Unannounced remapping | 0 | 0 | 0 | 0 |
| Inverted power reports during training | 0 | 0 | 0 | 0 |
| Reports withheld during training | 1 | 0 | 0 | 50 |
| Goal replies cut at test | 1 | 0 | 0 | 50 |
| Lamp ID and power, without separate coordinates | 100 | 0 | 0 | 100 |
| One opaque ID per effect | 1 | 0 | 0 | 50 |
| Opaque ID, demonstrations repeated twice | 100 | 0 | 0 | 50 |
| `set the red office lamp to off` | 100 | 0 | 0 | 100 |
| `set the red lamp in the office to off` | 0 | 0 | 0 | 0 |

**The sensors did substantial work.** The 22 ports represented the ten
colors, ten rooms and two power settings, with permuted addresses. The
learner discovered what to say for each signal. The environment had
already separated the three factors. With one ID per effect, repeating
the examples restored recall, and every new combination still failed.
Direct associations alone accomplished all 100 new goals with separate
ports. The rule for transferring between cues contributed no additional
successes here.

**A legal command can be dangerous.** In the adjacent version, the
speaker sent `set the red hall lamp to off` for the office request.
It copied a demonstration and switched off the wrong light. Every one
of the 100 new adjacent commands required exactly one transition absent
from training, such as `red → office`. The speaker could only choose
among observed successors of `red`. Further deliberation using those
same options cannot generate `office` there.

The last row has a different failure. Replacing `my` with `the` puts
both color and room after `the`. Every required transition was available,
but the competing uses of `the` prevented a useful choice. All 100
attempts entered a cycle before END. No incomplete command was executed.

### 2. Remembering across distance

In the [old experiment](../generation/README.md#a-case-the-model-cannot-represent)
the context before the verb discarded the color. We refit the two long
sentences under both assignments of the verbs and 16 byte encodings.
These are 32 controlled fits, distinct from the old 1,440 vocabulary
assignments. The new score is an exact greedy completion through END.

| From a color alone | Correct / 64 | Both colors / 32 |
|---|---:|---:|
| Induced separator | 0 | 0 |
| Spaces deleted, weak adjacent pairs used as boundaries | 32 | 0 |
| Every byte its own unit | 0 | 0 |
| Space supplied, only last unit used | 32 | 0 |
| Space supplied, earlier units retained | 64 | 32 |

Two examples were insufficient for this separator heuristic. In the
ordinary encoding the letter `l` scored 16 distinct left/right combinations;
space scored 12. The learner selected the encoded `l` in all 32 fits.
With the separator supplied, the memory result held after **1, 2, 8,
64 and 1,024** repetitions of `sometimes`: 64/64 at each distance.
Exchanging the retained histories after one repetition transferred the
donor's verb in 64/64 trials. The learner was prompted with the repetitions;
it generated the verb and END.

### 3. Transferring a consequence

With 120 training sentences, the separator rule recovered all 840
interior word starts. A guard could occur with `often walks home` and
guards with `often walk home`. Neither appeared in the `usually ...`
construction. Other nouns appeared in both constructions.

| Prompt | Direct associations | With transfer |
|---|---|---|
| `the guard near the lamp usually` | `sings softly` | `sings softly` |
| `the guards near the lamp usually` | `sings softly` | `sing softly` |

The subject and the intervening noun varied independently. For each
distance, both verb mappings and both training orders gave the following
totals. The first distance used one intervening phrase. Repeating the
phrase 2, 8 or 64 times tests retention under stress.

| Held out | Last unit only | Direct associations | With transfer | Complete pairs with transfer |
|---|---:|---:|---:|---:|
| Familiar subject and distractor in a new combination | 80/160 | 160/160 | 160/160 | 80/80 |
| Subject in a new construction | 64/128 | 64/128 | 128/128 | 64/64 |

On **unseen spellings** (`baker`, `bakers`) the transfer arm achieved
64/128 and 0/64 pairs. Both spellings vanished from memory. Reversing
the verb convention only in the hidden key also left all visible inputs
unchanged; the previously perfect completions then scored zero. The
learner has no evidence for that exception.

### 4. The information in one sentence

The first learner retained the same set of words and same last unit for:

```text
the pilot near the doctors often  → walks home
the doctors near the pilot often  → walk home
```

All **96 pairs** collided. Both cues were active, and the learner
withheld all 192 completions. No function of that state alone can
distinguish the two histories.

In a [separately locked follow-up](order/PLAN.md) we supplied two
possible rules: keep the **first** predictive suggestion, or keep the
**most recent** one. Every incoming word updated the rows where it had
learned a consequence. The circuit could eliminate one rule when the
next observed word supported only the other. **None of the 120 original
sentences distinguished the rules.** Replaying those lessons left both
possible. So did a new sentence with two singular nouns.

One additional raw sentence per fit did distinguish them:

> the guard near the farmers often walks home

`guard` predicted `walks`; `farmers` predicted `walk`. The observed
continuation eliminated the second choice. These nouns were disjoint
from the role-swap probes. We also exchanged the verb mapping and ran
the corresponding lessons under both training orders. The 192 trials
represent 48 distinct prompts under those four conditions.

| Order experiment | Completions following first | Following last | Withheld |
|---|---:|---:|---:|
| Original lessons only | 0 | 0 | 192 |
| Add one agreeing example | 0 | 0 | 192 |
| Add one example favoring first, shared rule | 192 | 0 | 0 |
| Swap the two registers at the prompt cut | 0 | 192 | 0 |
| Teach the opposite choice instead | 0 | 192 | 0 |
| Teach both choices at the same address | 0 | 0 | 192 |
| Learn the first choice only at the observed address | 96 | 0 | 96 |

Sharing carried the lesson from `often` to `usually`. When the two
constructions instead required opposite conventions, the shared rule
lost both candidates and withheld all 192. With one distinguishing
example per construction, separate rules followed each convention in
all 192. Sharing is useful precisely when the rule being shared applies.

Now consider `the doctors think the pilot near the singers often ...`.
Here the correct English continuation is `walks home`. Both outer nouns
favor `walk`. The two-candidate extension failed **all 16** such trials.
The reporting verb was also unfamiliar. The first and last predictions
agree, so neither available choice can select the middle one. Finding
a clause boundary and tracking its subject remain open.

### 5. Technical English

Each of [five files](../../colbert/knowledge) was held out in turn.
The 50 test paragraphs contained 3,561 whitespace-delimited words.
The learner recovered all 3,511 interior starts, with zero extras. After
removing spaces, the separate adjacent-pair rule found 2,960 starts,
missed 551 and inserted 16,184 false boundaries. This establishes that
the learner could identify a visible delimiter in this corpus.

Given the true prefix at each step, including the choice to end:

| Required next step | Count | Correct with transfer |
|---|---:|---:|
| Target unit absent from training | 1,367 | 0 |
| Known target but unknown preceding unit | 836 | 0 |
| Both available but transition absent | 997 | 0 |
| Observed transition available | 411 | 221 |
| **Total** | **3,611** | **221** |

The first three rows are disjoint. **3,200 decisions were outside the
available choices; 190 more went wrong despite an available target.**
The simplest last-unit baseline got 224 right. The full learner gained
one and lost four relative to it. The 411 is a ceiling imposed by these
training records and this choice of addresses. It does not establish
that all 411 can be predicted from the retained information.

Free generation started after eight words. Only 4/50 prompts had the
required next transition, and no held-out continuation had a complete
path through the learned transitions. The full learner encountered
14 missing addresses and 36 cycles. For example:

```text
Prompt: Moltar is an embedded AI platform for running
Output: on the page cache and the page cache and
```

In the separate within-file split it got 43/739 next steps correct,
with four missing addresses and six cycles in free generation. Those
ten paragraphs also occur in the 50 above. Across all 720 recorded
attempts (all unit rules, decoders and folds), 612 cycled and 108 hit
missing addresses. **None reached a natural end.** Exact continuation
is a strict test; many different continuations could be coherent. The
termination failure alone rules out complete prose on this panel.

## SYNTHESIZE — what the experiment establishes

A reader can remember a relevant distinction across a long delay, use
shared consequences to choose a word in a new context, and combine
familiar effects into a new successful request. Three constraints are
separable:

* **Which histories still look different?** Losing order made the two
  subject assignments identical.
* **Which alternatives can the evidence distinguish?** One contrast
  separated two supplied retention rules that 120 examples left tied.
* **Which actions are available?** Perfect memory cannot select a
  successor that the generator has no way to emit from its current state.

The next unresolved question is whether experience can create the missing
alternatives themselves: a new transition or a way to retain a word's
role within a clause. Those abilities, general conversation and autonomous
discovery of learning rules have yet to be demonstrated.
