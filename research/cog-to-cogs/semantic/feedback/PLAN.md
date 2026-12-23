# Can the consequences of a computation direct its next observation?

This is a [Lincoln Manifold Method](https://github.com/anjaustin/lmm/blob/55719c0a2308d1a3f29ca656ed7b6287be33bca2/LMM.md)
pass on the proposed role of Flynn in Moltar. The first two phases and
the comparison design precede the new calculations. [Findings](README.md)
cover reflection and synthesis.

## RAW — the unresolved question

A person checking the first successful kick in a game can work down
the list until one counts. The list itself already tells them where
to look next. The ruling tells them when to stop. Could the previous
economy of 51,000 disclosures instead of 204,800 be explained entirely
by stopping? How could we tell when feedback actually steers attention?

Consider the earlier report where two mistakes produced the right
count. A confident, repeatable result would be a terrible reason to
inspect that report less often. Which part of the computation could
reveal that it skipped the ruling? What if the observer also missed
it? A discrepancy between a prediction and the result requires some
prediction to have been made about the thing that went missing.

An obvious design would send all the evidence to a second reader.
That duplicates work and can duplicate a mistake. What is the smallest
message an observer could use? Could a change in the work left to do
be enough? Which information has to be present in the observer already?
Does it need to know the answer, the question, the meaning of the input,
or just the activity of the component it asked to work?

There is also a risk in giving an observer control of intake. A successful
shortcut can gradually shut out the evidence that would disprove it.
Who checks the things it chooses to ignore? How would we distinguish
learning to seek useful evidence from learning to avoid difficult cases?
What changes if the objective changes while the evidence stays fixed?

## NODES — separate the decisions

| # | Question | Tension or dependency |
|---|---|---|
| 1 | Who supplies the objective? | An accurate prediction of a bad outcome still meets a prediction target. |
| 2 | Which distinctions survived intake? | A missing premise can leave every later check satisfied. |
| 3 | What can the observer see? | A global decision can hide local progress. |
| 4 | What does it remember having asked? | A signal with no address may be interpretable in a known sequence. |
| 5 | Which observations are allowed? | Rereading, discovering a new fact and retrying delivery have different effects. |
| 6 | When should acquisition stop? | Saving work can masquerade as a better choice of where to look. |
| 7 | When should it change direction? | The same observation can require opposite actions under different goals. |
| 8 | How soon must the feedback arrive? | The value of a signal can expire before the next decision. |
| 9 | Which signal is causal? | A good fixed order or a larger budget can explain apparent gains. |
| 10 | Where does the task knowledge reside? | A simple controller can inherit complicated judgments from the sensor. |
| 11 | Who grades actions the observer never took? | Selection changes the evidence available for learning. |
| 12 | How stable is the loop? | Delayed or self-generated feedback can amplify a mistake. |
| 13 | Which changes are allowed to persist? | A useful temporary response can be a bad permanent association. |
| 14 | What carries across tasks? | Learning a switch in a designed space is a much narrower claim than discovering what to attend to in prose. |

## Comparison contract

**Scope.** These are exact retrospective calculations and new hypothetical
questions about the [sealed stress inventories](../redteam/scenes.py#L78).
The outcomes of pending rulings are enumerated possibilities. No original
grade, source, binary or model is changed. No device or model inference
is part of the comparison. Treat Flynn as a proposed observer. The
existing [analysis](../fidelity/README.md) supplies the archive checks and
reference rules. The first two checks below were explored in conversation
before this protocol. The two new questions were designed with knowledge
of the first inventory. This is a finite demonstration, with no blind
generalization claim.

1. Reproduce the 100 East inventories × 256 completions. For first score,
   compare reading all eight to a chronological scan that stops on the first
   counted kick. Verify the selected event. For exact count all eight
   independent rulings are required. In `g0`, reconstruct the 13 answer
   summaries and intervals for states with exactly one pending play
   affecting the first score. Compare the best single request using only
   that summary with access to the pending play's identity.
2. Restrict the new questions to Plays 00–07. The inventory, IDs and
   distances are given; rulings alone are hidden. Form two bands: under
   30 yards and at least 30. Ask **both**: did at least one kick count
   in each band? Then ask **either**: did all kicks count in at least one
   band? For both, yes requires one confirmed witness in each band;
   no requires a completely void band. For either, yes requires one
   completely counted band; no requires a confirmed void in each band.
   Defer otherwise. Any proof satisfying the specified rule is admissible.
   Check independently by enumerating compatible completions. Evaluate
   the same answer rule for every policy using only actual disclosures.
3. One action reveals the status of one uninspected play. Cost is one
   disclosure, independent of the result. Start in the lower band, use
   source order inside each band, and skip exhausted bands. The observer
   knows the queues, its last action and **one bit**: can the local test
   in the band just inspected now be decided? The answer engine has
   the receipts and the goal. The observer never receives the hidden
   statuses or the answer key. A separate comparison exposes only the
   raw counted/void bit to the same controller class.
4. Choose among all four mappings from a bit to stay/switch. Use only
   the total complete decisions after three disclosures on a separate
   six-item problem: two groups of three, the **both** goal and all
   64 outcomes. Report all scores. Break ties by preferring stay for
   bit zero, then stay for bit one. Freeze each mapping and reuse it
   on both eight-item goals. No adjustment on evaluation. This supplies
   the controller with the concept of two queues and the ability to
   switch; the local tests are programmed.
5. Primary comparison: `g0`, all 256 outcomes per question, **four**
   disclosures. Show every budget 0–8, including worst-case completion.
   For routing, issue every scheduled disclosure even after the proof
   would be available. Separately count actions to first proof. Compare
   with chronological order, the exact average across all same-size
   subsets, the best fixed subset for each budget, and the best adaptive
   choice. For a tie between best fixed subsets, use the earliest IDs
   within each band and then prefer more lower-band reads. Also show
   the range of losses across tied subsets. For early stopping compare
   to the best single fixed order allowed to stop. A global ready flag
   alone has only one unresolved path.
6. Interrupt the causal link. For each goal replay the complete schedules
   from every donor outcome on every target outcome, including self.
   This preserves the exact distribution of actions at each step.
   Also route using the other goal's local signal on the **same** outcome.
   Always compute proofs from the target's truthful observations.
   Count gains, losses and unsupported decisions. The equal-weight counts
   over all possible outcomes do not estimate any field frequency.
   Under these independent complete assignments every uninspected ruling
   splits the remaining possibilities equally; an absolute surprise
   score based on that split has a tie at every choice.
7. On `g0` compare every subset of feedback times after reads 1, 2
   and 3, at a budget of four. Timing is public and fixed ahead of
   time. Compute the maximum number of complete answers for a controller
   with memory receiving the local bit, the raw bit or any one bit
   computed from earlier observations at each allowed time. The time
   of a message cannot be used as an extra signal.
8. Check all 100 inventories with the same 30-yard boundary. Report
   by band size. Stress the starting choice by also trying each split
   after distance ranks 1–7 of `g0`, keeping the lower band first. Record
   failures to attain the optimum. These are related variants, with no
   additional independent samples. Do not replace an unsuccessful rule.

**Interpretation.** A steering effect requires more proved decisions
than the best fixed selection at equal cost and a loss of that advantage
when feedback is disconnected. Report safety, retained answers, and
observation costs separately. Failure in any condition stays visible.
Do not promote a controller based on this analysis. Device costs, learning
from external outcomes and transfer to independent sources require their
own comparisons, independent adjudication and replication.
