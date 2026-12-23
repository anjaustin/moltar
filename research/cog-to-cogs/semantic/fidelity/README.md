# What meaning must Moltar preserve?

**Question.** Given a source history, a question and a policy, how much
can Moltar establish, what would change the answer, and what additional
evidence would settle the rest?

This pass uses the [Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md).
It builds on the [red team](../redteam/README.md). The measurements here
are retrospective analyses of sealed cases. The proposals are untested.

**Finding:** two histories can agree on all 13 current answers, cited
plays and reasons for deferring. Give both the same new ruling. In one
history the first score is now known; in the other, it remains uncertain.
The difference is **which play was still in doubt**.

[Evidence limits](#reflect--which-differences-must-survive) ·
[Same update, different answers](#what-todays-citations-can-leave-out) ·
[Design and experiments](#synthesize--what-to-build-and-how-to-disprove-it) ·
[Measurements](results.json) ·
[Reproduce](#reproduce-the-analysis)

## RAW — field observations and open questions

In one game a kicker missed from 44 yards and later scored from the same
distance. The reader remembered the miss, overlooked the score, then
counted a different kick that had been ruled void. The resulting count
was right. Asked for the total, the reader gave 87 instead of 68. Asked
to show its work, it pointed directly at the kick that should have been
excluded. What exactly would an audit of the count need to check?

The words survived in storage. Even a perfect calculation over the
extracted events could miss the ruling. One tempting fix is a second
calculation. A second reader could also overlook the same words. How
would we know whether a check could detect the original omission?

Now take a bridge that passed inspection. An earthquake was reported,
then another pass. If the last message repeats the original inspection,
the difference we need may never have been recorded. What could any
reader infer from that message? Who could supply the missing distinction?
What should the assistant say about the last inspection while clearance
is unresolved?

An unresolved play can matter for the total while leaving the longest
kick untouched. Refusing everything would throw away useful knowledge.
Answering every question from the most likely reading risks a well
documented error. Which questions can safely be answered now? When
would one clarification settle several questions? Can the system name
the smallest unresolved issue and still give a useful partial result?

There is a longer horizon. Today's question may ask for a maximum.
Tomorrow's may challenge the winner, retract a report, or ask what
would have happened under a different rule. What information is safe
to forget when those questions have yet to be asked?

## NODES — partition by where the distinction lives

| # | Observation or decision | Dependency or tension |
|---|---|---|
| 1 | A statement, an event and the state of the world can differ. | What does the source establish, and who can speak for the world? |
| 2 | A delivered message can be a retry, correction or new observation. | Arrival order can disagree with event order. |
| 3 | A rejected write can leave a perfectly consistent older database. | Can the caller establish that all relevant updates were published? |
| 4 | A section boundary can hide a second subject. | Scope determines which conclusions depend on an unreadable update. |
| 5 | Repeated descriptions can name one event or several. | Equality of values cannot settle identity. |
| 6 | An exclusion can be outside every positive citation. | Local evidence competes with the need to account for the rest of the source. |
| 7 | A contradiction, an unfinished ruling and an incomplete inventory require different evidence. | Enumerating known alternatives cannot close an open inventory. |
| 8 | The question determines which distinctions matter. | The same uncertainty can block an exact result and leave a bound intact. |
| 9 | A number can be stable while its witnesses change. | The answer contract determines which proofs suffice. |
| 10 | Multiple procedures can depend on the same mistaken interpretation. | Independence depends on the information each procedure can access. |
| 11 | A correct proof today may omit a premise needed after tomorrow's update. | Compact memory competes with future questions, corrections and policy changes. |
| 12 | A user, source owner or new observation can add evidence. | A clarification has a cost and may leave several possibilities open. |
| 13 | Reopening every source has a device cost; a narrow search can miss evidence. | What can be certified from saved state, and when must the source be reopened? |

## Measurement contract for this pass

Define the objective in order: exclude unsupported commitments; retain
every answer whose value **and required evidence** can be established;
then measure the work, user effort and added information needed to expand
that set. A correct deferral, a supported bound and a complete answer are
different outcomes. No assumed traffic distribution or relative price
for those outcomes enters the calculation.

1. **Information lost in interpretation.** Use all four fresh operations
   on each complete named game in the four paired families. Count a
   request once. Compare the same imported event rows alone, with their
   exact source spans, with the intervening and surrounding bytes, and
   with both. Check the effect of including the header separately.
   Compare the structured rows on identical source bytes.
2. **Information absent at delivery.** Compare the two readings of
   the last pass for both questions, using complete delivered histories.
   Treat redelivery as an alternative world outside the arrival-order
   assumption. Separate that thought experiment from device accuracy.
3. **Information still obtainable.** Use the named East game in each
   64-row stress case. Enumerate outcomes of the eight pending plays.
   Measure what is already settled, what one truthful ruling would
   settle, and the minimum number of rulings that could justify each
   answer in each completed world. Keep any advantage from knowing
   the completed world separate from an executable questioning policy.
4. **Information needed later.** A follow-up suggested by the first
   three comparisons: suppose all eight rulings have arrived. Can a
   perfect cache of the 13 answer values now tell us what would happen
   to the count if a named play were excluded? Compare with retaining
   the witnesses as well. This is a hypothetical new question.
5. **Can today's proofs answer tomorrow's questions?** The fourth
   comparison found that keeping the count witnesses sufficed once
   every ruling was final. Revisit the first East log with some rulings
   still open. Give a hypothetical cache every current answer, reason for
   deferral, selected row ID and count interval. Withhold the underlying
   rulings. Group identical caches, then disclose one previously pending
   ruling, identical within each comparison. Check whether all 13 new
   decisions are determined. Separately ask what count would remain
   after excluding seven of the original eight plays, for each choice
   of the remaining play. These are prospective questions evaluated by
   enumeration, outside the original reader's interface.

## REFLECT — which differences must survive?

**A memory is sufficient for a task when every distinction that could
change an allowed answer, its justification or its response to an
allowed update remains recoverable.**

This is a testable definition for a declared task. General understanding
would also require discovering relevant distinctions in unfamiliar
evidence. That remains open.

Two checks follow. For every claim in memory, locate the source or
stated rule that justifies it. Then work in the other direction: for
every relevant distinction in the source, show where it survives in
memory or how it can be recovered. The first check catches an invented
score. The second catches the missing sentence that voided it.

### A perfect answer cache can forget the event

Take `g0`, the first [stress log](../redteam/scenes.py). In Game East,
29 kicks definitely count. Eight are pending. Consider two possible
complete resolutions of those same eight plays:

| | Which pending plays count? | Their distances | Added yards |
|---|---|---|---:|
| A | 00, 02, 04 | 21, 35, 27 | 83 |
| B | 00, 01, 05 | 21, 28, 34 | 83 |

The 13 correct values are identical: shortest 18, longest 50, first 21,
last 50, count 32, total 1,030, range 32; yes to at least 1, 29 and 30,
no to at least 37, 38 and 999. **What would the count be if Play 01
were excluded?** A: 32. B: 31. One question separates the histories.
The original count's required list of witnesses already separates them.

For each of the 100 logs we held the original inventory fixed and tried
all 256 completed outcomes. We compared outcomes only within their own
log. Of 25,600 completions, **10,784 shared all 13 values with a
different completion**. The values divided the completions into 19,260
groups. Asking about exclusion of each of the eight plays yielded
204,800 hypothetical requests. For **54,680**, even perfect knowledge
of all 13 values and the original undecided log left the new count
undetermined. Exact count witnesses distinguished all 25,600 completions.

How much extra information sufficed here? Given those perfect final
values, we tested all 256 fixed subsets of the eight play statuses.
No two statuses sufficed across all logs. **22 different sets of three
did**, including 01, 02 and 04. If allowed to choose the next play
after each reply, the worst case was two questions in 68 logs and
three in 32. The search tried every membership question that split
the remaining possibilities, minimizing the larger remaining depth.
This is a property of these distances and questions. It supplies no
general compression rule. The experiment assumes exact final answers
from a trusted source; those answers cannot be inferred from the pending
log alone.

### What today's citations can leave out

The count witnesses solved the previous problem. What happens while
some rulings are open? Consider the same game, `g0`. In both histories
the 29 certain scores come later, and Plays 04–07 are void.

| History | 00 · 21 yards | 01 · 28 yards | 02 · 35 yards | 03 · 42 yards |
|---|---|---|---|---|
| A | Pending | Void | Counts | Pending |
| B | Pending | Pending | Counts | Void |

Both have 30 confirmed scores and two unresolved plays. Both must
withhold the first score because Play 00 could count. Every one of
the 13 reference decisions agrees, down to the reason for withholding
or the ordered list of cited play rows.

**New evidence in both histories: Play 00 is void.**

* **A:** The first score is now Play 02, **35 yards**. The unresolved
  Play 03 came later.
* **B:** Play 01 is still pending. The first score could be **28 or 35
  yards**. The only ruling needed to decide between them is for Play 01.

Both count intervals narrow to 30–31. The distinction that matters for
the first score was absent from the previous answers and their citations.
It was present in the underlying rulings.

We checked all **6,561** assignments of counted, void or pending to
the eight plays of `g0`. Retaining the 13 decisions, their selected
row IDs and the count interval yielded only **1,601** distinct summaries.
For every state, we tried both rulings on each still-pending play.
We compared only cases with an identical summary and identical new
ruling. Of **34,992** such transitions, **4,761** belonged to groups
that disagreed on what to answer next. In every case the disagreement
concerned the first score. This counts transitions, including all members
of a conflicting group. It measures information loss in a hypothetical
cache with no access to the underlying source. The real journal keeps
that source. These are calculations on copies of the annotated rows,
using the [frozen reference rules](../context/oracle.py#L76).

### How much information is necessary?

For this one fixed inventory, ask eight counterfactual questions. Each
keeps one named play and excludes the other seven from consideration.
The count is 30 if the named play counts, 29 if it is void, and unsettled
if it is pending. Any two distinct assignments differ on at least one
of these questions. We verified that the replies distinguished all
6,561 states. Any self-contained memory answering those questions must
therefore distinguish at least that many states.

There is a matching construction. Save **which plays definitely count**
and **which plays could count**, including the definite ones. The difference
identifies the pending plays. Together these sets distinguished all 6,561
states. They recover the status of each play, so each new ruling can
update the sets and every question here can be recalculated.

With the inventory, ordering and rules given, exactly 13 bits suffice
for a fixed-length encoding of these statuses: 4,096 codes are too few,
8,192 suffice. If the current summary is given too, its largest group
contains 70 assignments, requiring seven additional bits in the worst
case. An index within each group suffices. These are information limits
for this finite task. They exclude the bytes needed for source text,
event positions, provenance, code and storage overhead.

**Where this construction breaks:** it assumes independent rulings.
Suppose either of two kicks could count. “Exactly one counts” and
“both count or neither does” give the same definite and possible sets.
The first condition fixes the number of additional scores at one;
the second permits zero or two. A general representation also needs
the constraints linking events. Even with a fixed number, the identities
needed for a complete citation can remain unknown.

This resolves the tension in node 11: specify the future questions
and changes the memory must handle. Merge two histories only if every
permitted continuation leaves the required decisions and evidence
equivalent, or retain a way to recover the distinction. A single
separating question disproves sufficiency. A finite test can establish
sufficiency only for the cases and continuations it covers.

### What could a perfect downstream calculation recover?

The reasoning is simple. Group cases by every input a hypothetical
procedure can see, including the question. It must make the same
commitment for every member of a group. If two members require different
answers, or one requires suspension, a commitment risks error. A common
answer also needs admissible evidence in every member. Count each request
in a group only when the group passes the relevant test.

We applied that test to 400 log instances (375 distinct source strings)
times four fresh questions: count, maximum, total and at least two.
Notebook names, pair positions, labels and hashes are excluded as clues.
Every case covers a single named game at the same revision. Here the
required witnesses are the selected digit positions, including all ties;
the source section is fixed by the request. A supported negative threshold
can have an empty witness list. In this panel, a positive threshold has
exactly two witnesses. The calculation uses the original reference
readings and considers both outcomes of a pending play.

| Information visible alongside the question | Stable value / 1,600 | Stable value and required witnesses / 1,600 |
|---|---:|---:|
| Imported event rows, including offsets | 250 | **0** |
| Same rows plus the stored header, including length | 325 | 100 |
| Same event rows plus bytes inside their spans | 850 | 800 |
| Same event rows plus bytes outside their spans | 825 | 600 |
| Same event rows plus both byte sets | 1,425 | **1,400** |
| Full source alone | 1,425 | 1,400 |
| Structured reader's typed rows | 1,425 | 1,400 |

These are finite upper bounds with zero errors across indistinguishable
inputs. Even a lookup table with all experimental labels could do no
better on those inputs. A high ceiling says the information distinguishes
the targets; it supplies no algorithm for reading new text. Length
alone happens to distinguish some examples. A paraphrase can destroy
that signal. The actual journal retains the entire source. Zero applies
only to the deliberately restricted event view.

The distinction between the two byte sets is useful. Labels and
“same/next” occur **inside** the extracted play spans. The rulings occur
**outside** them. A checker that reads every cited sentence can still
miss the sentence that invalidates the citation. On 25 pending ties
the maximum's value was stable but the set of winners was unsettled.

Why did a fresh query repeat a wrong review? Both operated on the same
events. Why did their checks miss the correction? Eligibility checks
look for rulings already converted to rows. Why could a ruling disappear?
The [legacy extractor](../events.c#L201) can accept a report after
recognizing its kicks without accounting for a later sentence about
their status. The [verifier](../context/verify.c#L66) has a different
calculation, with the same dependence on the inventory.

This resolves nodes 5, 6 and 10: **test independence by removing a relevant
fact from one path while keeping the original evidence available to the
other.** Can the other path find the omission, identify its effect and
preserve unrelated answers? Agreement when both paths are intact cannot
answer that question.

### When the distinction never arrived

For each of 100 sites, the messages said pass, then earthquake or failed
inspection, then pass. The last pass could be new or a retry. The two
histories were identical at the interface and in saved bytes. We used
both interpretations for two questions per site: last inspection and
current clearance. That gives 400 question–world combinations.

| Assumption | Stable values | Stable values with the required original revision |
|---|---:|---:|
| Both interpretations possible | 100 | 0 |
| A trusted source tells us whether the last pass is new or a retry | 350 | 350 |

In the first row, after an earthquake the last inspection passed either
way, but which inspection to cite depends on the missing distinction.
In the second row, 50 earthquake histories with a repeated old pass
still require reinspection under the stipulated policy. The origin flag
is a hypothetical extra observation. The device study assumed ordered
delivery. No claim here concerns an actual bridge.

This resolves nodes 1–4: classify what a new observation could change.
If the distinction is in archived text, reconsider the reading. If the
source never specified it, the evidence must come from elsewhere or
the answer must retain the ambiguity. If publication failed, establish
which revision the question is about. A database cannot report a message
it never received without an independent record of expected delivery.

### When one question is enough

Return to the East logs **before** any rulings arrive. Seven of 13
questions per log already have stable answers with witnesses. Eight
have stable numerical values. The difference is range: the fixed
extremes settle the subtraction, while the current rubric requires
every score for a range proof. A proof using the extremes and certified
bounds on every unresolved play could be evaluated in a separate study.
The original grade stands.

The log establishes 29–37 made kicks. A source authorized to resolve
Play 00 can help immediately:

| New evidence | Newly established questions in every log |
|---|---|
| Play 00 counts | First score, and yes to at least 30 |
| Play 00 is void | No to at least 37 |
| Any one other pending play counts | Yes to at least 30 |
| Any one other pending play is void | No to at least 37 |

For this set of questions, Play 00 does at least as well in either
outcome and better when it counts. For a user asking only the exact
count, **all eight rulings are necessary**. One authoritative complete
list could supply them in a single exchange. Information needed and
number of conversational turns are different costs.

| Number of individual rulings disclosed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Most questions guaranteed settled, out of 13 | 7 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 13 |

We checked the 6,561 partial assignments of eight plays (unknown,
counted or void) for each distinct pattern of answer and witness
equality. All 100 logs shared the same pattern. For each complete
outcome and disclosure budget, a procedure that already knows the
outcome can choose the most helpful subset. Its worst outcome bounds
any questioning strategy from above. Asking in play order attained
that bound at each budget. One limiting case is when every revealed
play is void and the first score is still unresolved.

There is a second distinction. A single counted play suffices to prove
“at least 30” in 25,500 of the 25,600 completions. A questioner cannot
know which play counts in advance. In the 100 all-void completions it
takes all eight rulings to establish **no**. These are exhaustive counts,
with no probability assigned to outcomes.

This resolves nodes 7–9 and 12: uncertainty is relative to a question
and a proof rule. A proposed assistant could say “29 are confirmed,
eight are pending, and the final count is between 29 and 37.” That is
a useful bounded result. It earns no credit as an exact final count.

## SYNTHESIZE — what to build and how to disprove it

### The most a reader can safely say

For a fixed question and policy, list the complete answers and proofs
allowed by each reading consistent with the evidence. **The intersection
of those lists is the full set of safe commitments**, provided at least
one reading is consistent and the list of readings is exhaustive. Every
answer outside the intersection has a counterexample. Every answer
inside it survives the same check in every reading. When several proofs
are acceptable, one common proof suffices. The present tests specify
which witnesses are required.

If the intersection is empty, try a narrower claim. In history B after
the new ruling, “the first score was 28 or 35 yards” survives both
readings. “Was Play 01 counted?” separates them. Asking about Play 03
adds nothing. This gives a practical test of a clarification: **show
two remaining possibilities that answer it differently and explain
what that difference would change for the user.**

This rule has two failure modes worth measuring separately. Leaving
out a possible reading can license a false claim. Adding an impossible
reading can suppress a justified one. Both matter under the reliability
gate. For open prose, the hardest unresolved step is establishing that
the reader has considered every relevant possibility.

### The possibility space

There are three distinct ambitions. **Faithful reading** asks what the
sources actually assert. **Justified inference** asks what follows under
stated assumptions. **Knowledge of the world** also requires evidence
that the sources are authoritative, current and sufficiently complete.
The same sentence can support “the register records a pass” while
leaving “there is current clearance” unresolved. Physical safety would
require further evidence and expertise.

The five original dimensions still apply. For each, specify a distinction
the system must preserve, a change it must ignore and a way to obtain
missing evidence. This makes the scope of a claim about understanding
explicit.

| Dimension | Must respond to | Must remain stable under | If unresolved |
|---|---|---|---|
| Scope | A second game or site implicated by an update | A change confined to another known site | Reopen boundaries; ask which site or game |
| Identity | A distinct event with identical payload | Another account of the same event | Obtain event IDs or retain both possibilities |
| Validity | A correction, exception or void ruling | An irrelevant later observation | Locate the governing rule, authority and target |
| Completeness | Evidence of omitted or pending events | Reordering an exhaustive list for a count | Seek a coverage declaration; return only justified bounds |
| Conclusion relevance | A changed premise, policy or time horizon | New evidence with no possible effect on this claim | Recheck dependencies, including assumptions about delivery |

The largest opportunity is to let the system **explain which missing
distinction matters and obtain it**. Different mechanisms address
different limits:

| Candidate approach | What it could add | A decisive failure |
|---|---|---|
| Structured source or author confirmation | Event identity, ordering, authority and explicit closure at entry | Two independent deliveries of one event still change the count |
| Rule-based reading with complete clause accounting | Auditable coverage inside a declared language | A qualifier disappears while its clause is marked handled |
| Frozen LFM2 proposes interpretations or objections from original text | Candidates for unfamiliar wording and long-distance links | A model proposal becomes evidence without a source or introduces unsupported links |
| A separate source reader searches for omissions | Discovers counterevidence absent from proposed facts | It approves the same wrong reading after an event is removed from the proposed facts |
| Several compatible interpretations with exact reasoning | Answers that survive uncertainty, including bounds and alternatives | A plausible interpretation is missing, or a conflict yields an unconditional answer |
| Clarification or retrieval from an authoritative source | Adds a distinction unavailable in the current input | The answer to the follow-up cannot affect the requested decision |
| Saved proofs with explicit dependencies and selective rereading | Retains unaffected answers while reopening disputed evidence | An unobserved update is silently treated as irrelevant |

No mechanism in this table establishes the entire chain. A particularly
important assumption is that the proposed interpretations cover every
relevant reading. Agreement across a narrow set can recreate the original
failure. A finite grammar can be checked against an explicit specification.
Free prose requires independent challenges and a way to record what
remains unaccounted for. An unparsed sentence is not evidence of absence.

### Proposed decision procedure

1. **Receive.** Record source, immutable bytes, source sequence, event
   identity where supplied, observation time, effective time, and which
   prior assertion a correction supersedes. Capture missing sequence
   numbers and rejected writes outside the journal that might be full.
   Without a trusted expectation of delivery, restrict claims to the
   evidence received through a named revision.
2. **Interpret.** Keep assertions, reported events and conclusions
   distinct. Account for each source clause as evidence, exclusion,
   qualification, established irrelevance or unresolved material.
   Preserve the original bytes behind every disposition. Unknown scope
   may affect more than the first recognized subject.
3. **Challenge.** Give a second procedure the original source and
   question before showing it the candidate reading. Ask which assertion
   could be missing or misbound, and which exclusion could invalidate the
   proposed result. Compare the two inventories. A second reader can
   supply a counterexample; agreement alone supplies no guarantee.
4. **Decide.** For the requested scope, time and policy, seek two
   compatible readings that require different answers or witnesses.
   If ambiguity matters, give a justified bound or describe the
   alternatives and request the observation that separates them. If
   no reading is consistent, report the conflict. If the search is
   incomplete, say which check is outstanding. A failed search establishes
   uniqueness only when all relevant alternatives were covered.
5. **Review.** Save the claim with its positive witnesses, exclusions,
   closure and delivery assumptions, open questions and policy version.
   Keep the identities of unresolved events, their order, which claims
   they could change and any constraints on their joint outcomes.
   Reopen the source when a dependency changes or a new question needs
   a distinction the saved reading cannot resolve. Measure selective
   reopening against a full reread, including the cases both get wrong.

For example, in a proposed invoice test, two statements can both say
“$80 paid”. One describes a single payment; the other describes a $100
payment and a $20 reversal. A balance question alone cannot establish
which history occurred. “Was a refund issued?” also requires distinguishing
a refund from a reversal. An assistant could ask for the transaction
record and explain which distinction it needs. This transfer example
has no measured results yet.

### First discriminating experiment

**Decision:** test the ability to find a missing premise before investing
in a new general reader. This isolates the shared failure in nodes 6
and 10, the future-question failure in node 11 and the cost in node 13.

* **Reserve before development.** Keep the previous failures as public
  regression cases. Have independent authors prepare fresh prose in
  two domains, game reports and payment histories. For each domain
  reserve separate 50-pair answerable panels for identity, eligibility,
  scope, completeness and relevance. Include equal-value/different-proof
  contrasts, harmless wording changes, and questions revealed only after
  the first reading is persisted. Include pairs that agree on all
  current answers and citations, then diverge after an identical update.
  Reserve separate uncertainty panels for missing, conflicting, late
  and unobservable evidence. Never count
  a required suspension toward the answerable quota.
* **Adjudicate first.** Two independent reviewers identify sources,
  events, admissible readings, decisive spans and expected changes without
  access to predictions. Preserve disagreements. Fix which claims need
  exact witnesses, which allow alternative proofs and which allow bounds.
  Separate questions about the record from questions about actual events.
* **Vary where information is available.** Keep the question fixed.
  Supply the correct reading, remove an essential premise from the
  reading while preserving it in the source, remove it from the source
  too, then supply a trusted clarification in a separate condition.
  Include a matched irrelevant deletion. Evaluate natural extraction
  separately from these deliberately altered inputs. The system receives
  no paired example, hidden label or intervention description.
* **Compare** the frozen verifier, rereading only cited spans, checking
  the complete original source independently, and that same check with
  one permitted clarification. Measure recovery, appropriate suspensions,
  premature approvals, unnecessary questions, original successes lost
  and the value of each clarification. A checker that accepts an omitted
  ruling fails; a checker that rejects every intact reading also fails.
* **Freeze and run.** Lock sources, test cases, graders, build hashes
  and order before collection. Preflight journal capacity including
  saved claims and updates; isolate intentional write failures. Use the
  M4, sanitizer build and physical Motorola. Keep chat, retrieval,
  sessions and the frozen checkpoint unchanged. Any experimental model
  calls complete naturally. Separate extraction, interpretation, challenge,
  reasoning, verification, bytes stored, peak memory, first text, completion
  and client residual. Measure full rereads and clarification turns separately.

**Success criteria for each answerable panel:** 100/100 complete
supported answers, 50/50 intact pairs, zero unsupported approvals and
zero lost correct answers. Require every missing-evidence case to identify
the actual blocker, and verify that relevant clarification changes only
dependent claims. Score ability to recover an answer separately from
ability to detect a problem. Stop after the locked comparison, retain
failures, and require independent replication before promotion.

**Loop back** if two cases requiring different actions are still identical
at the interface: revisit what the source can supply. If different inputs
collapse into one reading, revisit the representation. If the reading is
correct but the proof fails, revisit the rule or computation. If the proof
is correct but the sentence overstates it, revisit delivery.

## Reproduce the analysis

From the repository root, with Python 3.9+ and assertions enabled:

```sh
F=research/cog-to-cogs/semantic/fidelity
python3 -IB -m unittest discover -s "$F"
python3 -IB "$F/bounds.py"
```

The [analysis](bounds.py) reads 25 controlled phases of Motorola observations
from `build/cog-to-cogs/semantic-red-evidence.zip` or a ZIP path supplied as
the first argument. It verifies the [original seals](../redteam/REPRODUCE.md),
the regenerated inputs, reference annotations and the hashes of all
records it uses.

Without the ZIP, `python3 -IB "$F/bounds.py" --replay` rebuilds the
unchanged standalone reader in a temporary directory and replays only
the controlled cases used by the analysis. It requires `make`, a C
compiler and zlib. Every phase must match the frozen observation digest
before analysis. Neither path needs DROP, a model or a phone. Both
produced the same [JSON](results.json), SHA-256
`1fa09dbcb8019233124b89f09c8208c2dee275a3600238bfb9a82f29b614c857`.
The [tests](test_bounds.py) compare the export byte for byte and
recount the 34,992 transitions separately. Without the ZIP the export
test uses the local build. In `continuations_g0`, `?`, `+` and `-`
mean pending, counted and void in play order. In `one_disclosure`,
`00 1: first,30` means that confirming Play 00 settles the first score
and the threshold of 30; `0` indicates a void ruling.

The same AI developed the earlier reader and this analysis. The new
counts describe the declared finite examples, including repeated
patterns. They are neither field frequencies nor an independent
replication. No new handset performance was measured.
