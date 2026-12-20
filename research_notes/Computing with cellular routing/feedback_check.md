# Feedback on nine switches: independent CPU audit

## What explains the 0, 16 and 32 errors?

### Takeaway

Every reported intervention and subtotal reproduced. A conventional register with **one persistent bit** matched every live prediction and every post-example endpoint. The two final probes in each history always have identical error indicators. [Original claims](learning.md#L53-L70) · [Replay and register comparison](feedback_check.py#L96-L184)

### Cited Findings

From the repository root, standard-library Python, CPU only. The [script](feedback_check.py#L1-L21) imports the unchanged [simulator](../../research/ca_routing/fabric.py#L103-L161) and refuses optimized execution.

```sh
python3 -B -I -S 'research_notes/Computing with cellular routing/feedback_check.py'
```

- Boot from blank with isolated sites `0,0,0,3,6,6` to 171. `R(a,b)` uses slot 5, reads pulse presence at site 8 at tick 6 and finishes all 12 ticks, restoring the word. Teach two consecutive polarities `h,k`, each on both `a` values at `b=0` in either order, with `y=a XOR polarity`. Score `a XOR k` on both `a` values at `b=1` after teaching. Four order combinations per `hk` give eight probes per column. [Protocol](learning.md#L44-L56) · [Boot and reads](feedback_check.py#L49-L66) · [Scoring](feedback_check.py#L137-L184)
- Predict `p` first. Write `(A,late_b)=(p,5-y)` twice, then `(1-p,4+y)` twice, always `B=0`. Carry forward the word and ignore write answers. The host retains the original prediction, supplies the label, complements, slot selection, clock and return path. One read plus four writes costs **30 injected pulses, 60 ticks** per example, excluding boot and final probes. The verifier separately calculates expected states; its comparisons never choose live frames. [Schedule](feedback_check.py#L84-L93) · [Controller and verifier](feedback_check.py#L110-L134) · [Frame costs](../../research/ca_routing/README.md#the-nine-cell-experiment)

Errors from [all 16 histories per arm](feedback_check.py#L137-L184). Grouped arms were run separately. The register and last three rows are additional checks.

| Intervention | 00 | 01 | 10 | 11 | Total /32 |
|---|---:|---:|---:|---:|---:|
| Live; identical second-block tape; register | 0 | 0 | 0 | 0 | 0 |
| Discard every write result; reset before probes; force `p=0`; cold `p=a` | 0 | 8 | 0 | 8 | 16 |
| Force `y=0` | 4 | 4 | 4 | 4 | 16 |
| Open loop as specified | 0 | 0 | 8 | 8 | 16 |
| Swap labels in both blocks; tape from opposite `h`; transplant endpoint from opposite `k` | 8 | 8 | 8 | 8 | 32 |
| Tape from opposite `k` only | 8 | 8 | 8 | 8 | 32 |
| Tape from opposite `h` **and** `k` | 0 | 0 | 0 | 0 | 0 |
| Opposite `h` tape for the first example of block two, then resume live | 0 | 0 | 0 | 0 | 0 |

### Inferences

- **Exact reduction.** Let `S[0]=171, S[1]=267`. Only `E=gate(0,0,late_b=4)` moves the word among these write choices. A disagreement sends two `E`s, exchanging endpoints. Thus `q′=q XOR p XOR y`; live `p=a XOR q` reduces this to **`q′=a XOR y`**. One labelled row determines the whole task. The register starts at zero, predicts `a XOR q` and makes that assignment. All 16 `(q,a,b,y)` transitions and repeats passed. The final rows vary an irrelevant input; 32 is a deterministic probe count with 16 paired outcomes, no independent-trial interpretation. [Maps](feedback_check.py#L49-L81) · [Assignment and checks](feedback_check.py#L100-L184)
- **What crossed replay actually breaks.** If `v` starts block two, the live tape is `(v XOR h, (1-v) XOR k)`. The opposite-`h` donor shares the second teacher stream and orders; it changes only the first recorded bit. This leaves `q=1-k`. The second recorded bit equals its label, suppressing correction even though the recipient now predicts differently. Restoring live feedback fixes every case. With both bits replayed, odd tape differences cause failure and even differences cancel: pooling all four donor choices gives **64/128** errors. Changing donor `k` also changes the donor's teaching history. None of these changes the recipient's labels or tests another context. [Tapes and intermediate-state checks](feedback_check.py#L142-L184)
- **Comparability.** Swapping the two labels always teaches the complement; transplant supplies the wrong endpoint directly. Neither estimates chance performance. Discarding results preserves within-frame toggles; `freeze=True` changes routing. Open loop sends `(a,5-y)` twice then `(0,5)` twice. It toggles once per positive-polarity block, succeeding after block one from 171. Its eight writes per block include six `A=0` and two slot-4 choices versus four of each live. Cold feedback keeps those timing counts matched. I found no numerical error in the note. [Controls](learning.md#L60-L70) · [Checks](feedback_check.py#L110-L134) · [Freeze semantics](../../research/ca_routing/fabric.py#L112-L148)

### Gaps

The evidence supports a hardwired supervised correction retained in the field. A wrong endpoint, failed repeat, failed restoration or disagreement with identical replay would falsify that specification. For a broader adaptation test, lock the controller and readout before choosing new tasks, stop teaching, and require lower error on genuinely new inputs than under matched broken feedback. Test any claimed advantage separately against an equally informed register or lookup. Here the register ties exactly and design followed inspection of transitions. [Original design disclosure](learning.md#L42-L44) · [Register test](feedback_check.py#L137-L158)

## Can one prediction support two independent contexts?

### Takeaway

**No under the stated interface.** Even an arbitrary finite write sequence chosen from `(a,b,p,y)` can satisfy at most **24 of 32** equally weighted single-example assignments per eligible cycle. [Exhaustive rotations and conflicts](feedback_check.py#L201-L229)

### Cited Findings

- One common settled boot. Require the fixed `R` answers `a XOR q[b]` for all four polarity pairs. From each established pair, for either `a,b,y`, predict `p=R(a,b)`, then immediately set `q[b]=a XOR y` and retain `q[1-b]` by the end of the update. Permit any string of complete `gate` frames at slots 4, 5 or 6. The controller has no earlier history, extra observations, auxiliary state across examples, reloads, adaptive stopping or decoder changes. [Claim audited](learning.md#L122-L123) · [Frame contract](../../research/ca_routing/fabric.py#L151-L161)
- All 512 words are preparable by isolated boundary pulses. I independently propagated sets of arrival times in site order and matched both successor and answer for **512 × 12** cases. The 12 settings give eight schedules and three settled maps: nine identities, one `E`, and two copies of `D=gate(0,0,late_b=6)`. This counts transitions; the two `D` settings can read different rows. [Independent sweep and boot search](feedback_check.py#L23-L67) · [Prior enumeration](reachability.md#L18-L19)
- Closing every boot under all 12 maps leaves exactly 16 boots able to reach all four tables. In table order `10,9,5,6` (bit `a+2b`), their `E` cycles are `(171,411,267,315)`, `(235,475,331,379)`, `(427,155,11,59)`, `(491,219,75,123)`. Each has one word per table and `D` fixes every member. [Full closure](feedback_check.py#L67-L81)

### Inferences

Every write string on such a cycle is a rotation by its count of `E` modulo four. At `a=b=p=0,y=1`, 171 must reach 411 (`+1`), while 315 must reach 267 (`+3`). In each cycle, grouping the 32 cases by observable `(a,b,p,y)` gives eight pairs needing `(0,0)` shifts and eight needing `(1,3)`. At most `8×2+8×1=24` can pass. The redundant-answer control below attains this bound. The conflict persists even when success requires only the output table. [All four rotations tested per case](feedback_check.py#L201-L229)

### Gaps

The bound concerns immediate exact retention with this sensor and frame alphabet. It leaves controllers with remembered history, additional sensing or different permitted writes open. [Interface](learning.md#L122-L123)

## What does one more returned bit buy?

### Takeaway

One additional balanced answer suffices with a **changed write schedule and external logic**. All 128 assignments and their repeats passed. The original four writes alone can correct the addressed context while corrupting the other. [Construction and tests](feedback_check.py#L187-L229)

### Cited Findings

- Read `p=R(a,b)` and `r=R(a,1-b)` before writing. The host computes `t=b XOR r`, `d=p XOR t`. Send `(t,5-y)`, `(1-t,4+y)`, then `(1-d,4)` three times, always `B=0`. Costs: **two reads, five writes, 42 pulses, 84 ticks**. Charge the host for retaining inputs and replies, selecting `1-b`, returning one more bit, two XORs, complements, label timing and sequencing. The same sensor can be reused. No write answers or saved task state enter this policy. [Implementation](feedback_check.py#L187-L198) · [Frames](../../research/ca_routing/README.md#the-nine-cell-experiment)
- For all 16 eligible words × both values of `a,b,y`, compare all four restored outputs to an independent two-bit assignment, and require exact word stability on a fresh repeat of the successful policy. Copy and invert run the same second read and replace its return. Their frame budgets match; the number of `A=0` writes depends on `d`. [Scoring](feedback_check.py#L187-L229)

| Errors | Any failure /128 | Taught row /128 | Opposite `a` at `b` /128 | Other context /256 |
|---|---:|---:|---:|---:|
| Original four writes | 64 | 0 | 0 | 128 |
| Copy `p` over `r` | 32 | 32 | 32 | 64 |
| Invert `r` | 64 | 64 | 64 | 128 |
| Extra answer intact | 0 | 0 | 0 | 0 |

- Teach each context once at the **same** `a`, both orders, both choices of `a`, all starts and teacher pairs. Score the opposite `a` at both contexts. Matched: **0/512**. Swapping labels: **256/512**, entirely from unequal polarities (256/256 there; equal pairs unchanged). Scoring every teacher stream against all four targets: **1,024/2,048**. Swapping only unequal pairs guarantees both labels are wrong. [Complete paired control](feedback_check.py#L231-L248)

### Inferences

The cycle in `(q[0],q[1])` is `00→10→11→01→00`. The first two writes advance `t XOR y` steps; the last three subtract `d` modulo four. If `p=y` these cancel. Otherwise `d=b XOR q[0] XOR q[1]` picks `+1` for zero and `−1` for one, flipping exactly the addressed bit. The host computes direction; the teacher controls only the first two late slots. Copying `p` makes the extra read dispensable and gives the one-answer optimum. [Cycles](feedback_check.py#L67-L81) · [Policy](feedback_check.py#L187-L225)

### Gaps

Retention is checked at update boundaries; intermediate rotations can change both contexts. This is a designed two-bit write with a fixed decoder. The additional answer is minimal in the stated observation model; frame count and host circuitry were not minimized. No blind transfer or hardware feedback was tested. [Test scope](feedback_check.py#L187-L248) · [Hardware limits](../../research/ca_routing/README.md#interpretation-and-limits)
