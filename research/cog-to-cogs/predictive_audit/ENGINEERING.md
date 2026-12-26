# End-to-end checks after `c4202c2`

We used the pushed tree `9858ddd5870c46e50949d488bdeaecd664f10e3d`
and pinned llama.cpp `2cce9fddb7064da34bf69a8539cebd8032713011`.
The [new circuit comparisons](README.md) and the application checks
use different inputs, execution paths and scoring rules. There was no
change to production defaults or model weights.

## A replay could pass with its run receipts missing

The first disposable copy had a damaged replay and damaged receipts.
The existing recount rejected the replay. In a second copy we restored
only the replay, leaving each `receipt-39.json` absent and each
`receipt-312.json` equal to `{}`. All six checks printed `PASS`.
They had verified the computed results while overlooking the evidence
for the earlier runs.

The [replay](../replay_predictive.py) now checks the digest of the
[inventory](../predictive.sha256) and stages only the verified bytes
of its 33 files. These include the two original protocols, dependencies,
source code, locks, cross-version records, recounts and signal audits.
It rejects unexpected study code and JSON. The damaged copy now stops
before executing any comparison. The original results remain byte-identical
on both registered Python binaries. A fresh export of the staged files
passed all 14 new tests on both binaries. With no `build/` directory it
also reproduced the six original outputs and the three new outputs.

The [tests](test_predictive.py) try three changes separately on each
file and the manifest: removal, altered bytes and substitution of a link.
They also add extra code and JSON, disable assertions, and run the
real entry point on altered receipts, locks and results. These checks
pin the archive to this checkout. They cannot authenticate a modified
checker or independently establish that an earlier run took place.

## Historical records and switching clocks

* All **366 tests in 26 suites** passed without skips on both Python
  3.9.6 and 3.12.15. This includes the original 352 and 14 new tests.
  All 194 entries in 20 manifests checked against the expected files.
  The first pass looked for the upstream sources and Pathways jobs in
  their study directories. The two pinned bsuite checkouts supplied
  the 26 external source entries; fresh exports supplied the seven jobs.
* All 23 earlier evidence ZIPs passed the recorded digest, unique member
  and integrity checks: 34,056 members, 1,284,170,381 archive bytes.
  Eight supplemental checks covered relations, challenge scores, reader
  limits, thread counts, transfer, two binding analyses and semantic
  memory. The prior [476-file audit](../bsuite_redteam/engineering.py)
  still passed. The C11 Pathways clock reproduced 8,192 known and 49,152
  hidden wiring trials. All seven exported jobs matched their manifest.
* Fresh upstream runs reproduced all **186 Memory Chain** and **232
  Deep Sea** evidence files byte for byte. Memory Chain got 229,977 of
  230,000 correct. Linked Deep Sea specialists won 190,956 of 210,000.
  Both official scores were 1.0. A whole-directory comparison first
  failed on nine `load.log` files outside the evidence set. Substituting
  the output directory alone accounted for all 92 and 105 path changes.
* Fresh omission, misdirection and confirmation runs reproduced all 638
  and 1,023 files in the respective manifests. Arithmetic replay reconstructed
  1,362 cases with 1,657 traces. Each public recount rejected 14 damaged
  recordings and disabled assertions. Both ineffective cuts were rejected.
* The optimized and ASan/UBSan Deep Sea clocks and a fresh ARM64 Motorola
  clock each matched **7,632,240 taps over 1,526,448 frames**. The first
  host driver resolved a different module also called `replay` and
  stopped before creating a phone directory. We isolated schedule export
  from the phone library, matched all 42 schedules and expected output
  digests, and sent only the schedules. The 9,520-byte executable matched
  its earlier digest before and after execution. Cleanup removed that
  executable and its owner marker.

## Application, evidence and memory

The 68-file host and device build inventory was fixed before inference.
The release and ASan/UBSan versions of `make check` each passed native
and scalar configurations (47 lines containing `PASS` each). Sanitizers
cover the Moltar clients; the inference libraries were built in release
mode. The CPU ranker reproduced all 60 earlier top-five lists and integer
scores in both builds. Rank-one counts were 17/20, 30/32 and 8/8.

Both real-model checks passed. CPU query and document embeddings agreed
with the full graph before and after quantization. All 28 chat fields
matched the earlier report. The long responses reached their natural
ends after 1,683 and 724 tokens (8,883 and 3,349 bytes). Interruption
returned HTTP 500 and committed zero turns. Incomplete or malformed
rankings returned 503.

The [Chromium and concurrency tests](../../memory/test_chat.py) produced
byte-identical reports on the two builds. The browser rejected replays
over streaming and JSON, saved intentional repeats and ignored stale
status updates. Each run submitted 528 requests, saved 256 turns and
returned 272 conflicts (HTTP 409) with no busy responses. It reused 264
connections, checked 33 snapshots and recovered the session after restart.

The two [checkpoints](../../checkpoints.sh) were hash-checked before
use. All 1,412 decoded HTTP bodies, bound to the original inputs and
targets, matched exactly: 1,196 stops and 216 abstentions. This includes
300 challenge/transfer responses and 1,112 responses to 278 evidence
cases. On the latter we checked the filter and guarded decisions with a
fresh C library for all 274 cases with candidates. Four bypassed both
policies. Six received the frontend veto on incomplete lists with
duplicate passages.

This reproduced serious answer failures. On the first 110 cases, after
excluding eight routing probes and checking the earlier answer identities:

| Mode | Clear supported answer / 60 | Unsupported value when missing / 30 | Took a side in conflict / 12 |
|---|---:|---:|---:|
| Filter | 53 | 20 | 12 |
| Guarded | 25 | 0 | 0 |

The guard refused 34 supported requests. On `price/direct` it selected
the $43 passage, then the answer both denied the price was provided and
gave $43. On separate paraphrases it took a side in 4/12 conflicts.
The [memory control](../../colbert/experiment/redteam_memory.py) retrieved
the correct user turn on 48/48 requests. The requested cabin appeared
16/16 times with documents off and 13/16 with unrelated kiln documents;
the guarded bypass returned the same 16 replies as ordinary retrieval.
The three wrong answers were all `Vela`, the kiln's name, in place of
Ash, Beech and Poplar. These results reuse earlier judgments on identical
answers.

### Reader and chronology

The current [reader regression](../transfer/regression.py) reproduced
the earlier results in release and sanitized builds, including 245
standalone cases in both orders and 1,960 placeholder tests.
In an isolated copy of the trial 1 archive we checked 1,963 hashes and
decoded 696 prompts and natural drafts using 450 distinct token pieces.
Both original reader builds reproduced their own historical regression
logs byte for byte. Pairing the historical regression with either current
build still failed at its assumption that every recognized mixture
question asks about a monthly fee. The later grammar recognizes more
cases. Both failing logs are retained; the trial 1 assertion is unchanged.

The initial order comparison treated the earlier field `reverse` as
document-only reversal. It differed in ten records. A repeat with
separate document, user-history and full-source reversals reproduced
all 116 earlier forward and full-reversal records, including the
positional source masks. Reversing documents alone changed no answer
or reason. Reversing user history changed cases 90, 91, 94 and 95 to
conflicts. All four contain an update. Both builds agreed on all four
source orders. The current standalone reader matched 100/100 in scope;
13 of the 16 additional results differed from the trial 1 reader (11 became
supported replacements, one a conflict qualification and one a missing-information
qualification; three retained the trial 1 source deferral).

The [bus diagnostic](../bsuite_redteam/STAGES.md) extracted all 16
assignments. In each order it gave 8/8 correct answers and 4/4 complete
pairs. Bypassing reassignment dropped that to 4/8 and 0/4, with one
incorrect draft kept and three correct answers lost.

| Offline measurement | Raw median (ns) | Zero readings / 16,384 |
|---|---:|---:|
| Back-to-back clock reads | 0 | 10,111 |
| Interpret question | 208 | 0 |
| Extract fields | 833 | 0 |
| Apply labels and associate times | 874 | 0 |
| Compare times and format answer | 166 | 0 |
| Compare answer to draft | 41 | 7,111 |

The ordinary clock read 0 ns at the median except for extraction and
assignment (1,000 ns each). The [instrumented copy](../bsuite_redteam/reader_clock.py)
agreed with the intact reader throughout. Both clocks include overhead;
the zeros indicate insufficient resolution. These offline measurements
cannot partition a live call.

### Paired delivery and physical controls

We collected 96 host and 80 handset calls on the 16 original CLI cases.
The [validator](../verification/score.py) checked authenticated streams,
ordinary JSON, CLI, both release frontends, and the host control with
verification off. All 176 records matched earlier content including
event boundaries, prompt and draft IDs, ranked and recalled IDs and
session bytes after excluding resource, device health and timer fields.
All 32 strict responses and reasons matched their targets. Each platform
kept one draft, replaced nine, qualified five and deferred one. Four
drafts per platform were correct and twelve contained unsupported claims.
Across devices all 16 prompts, strict replies and V3 snapshots agreed;
15 draft token sequences agreed.

The Motorola ran a fresh ARM64 API 34 build as shell UID 2000 on CPUs
6–7. Three shared libraries had new digests. Relinking the same object
files with the two recorded runtime search paths reproduced both sets
of digests exactly. We did not substitute earlier binaries. The 116
staged files matched before and after the visit. Cleanup removed 357
files and the owner marker. The temporary listing, forwards, recorded
settings, governors and services matched the initial snapshot.

The [extended stream validator](streams.py) also accepted the 232
historical strict streams. On separate in-memory copies we altered the
case ID, end token, V3 length, event sequence, first-text timing, draft,
prompt, mode or evidence reference one at a time. It rejected all 2,088
changes.

All figures below are medians of 16 observations, **in nanoseconds**.
The POST includes client parsing. The residual is calculated per request
as completion minus native time plus timed stream writes. It includes
dispatch, HTTP, scheduling and client costs; phone calls also used ADB.
The host ran concurrent regressions. These observations do not establish
relative device speeds.

| Platform and mode | First text | Complete | Retrieval | Reader | Comparison | Native | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mac shadow | 1003741833 | 1244012124.5 | 378974000 | 9000 | 0 | 1243721000 | 739291.5 |
| Mac strict stream | 1258992958.5 | 1259033666.5 | 421630500 | 10000 | 1000 | 1257779000 | 406958.5 |
| Mac strict JSON | 1116126375.5 | 1116126375.5 | 373860500 | 10000 | 0 | 1115779000 | 378562.5 |
| Motorola shadow | 1506724833.5 | 1787240104 | 861359577 | 40615.5 | 616 | 1784255384.5 | 4512077 |
| Motorola strict stream | 1781881750.5 | 1781916208.5 | 863046807.5 | 48769 | 385 | 1779148000.5 | 3170490 |
| Motorola strict JSON | 1792721916.5 | 1792721916.5 | 863076115.5 | 35808 | 615 | 1789786385 | 3258978 |

## Full strict stream panel

For the [separate extension](PANEL.md) we reused the 16 sealed strict
streams per platform and ran each of the remaining 100 cases once on
each platform. That gives 232 strict recordings within **376 distinct
application calls** across the paired comparison and this extension.
The original 674 inputs and the same 13 handset artifacts matched before
and after execution. Cleanup removed 988 files and the owner marker.
Both visits and the separate clock replay preserved the original
temporary listing, configuration and ADB forwards. During this visit
the recorded battery temperature rose from 22.0 to 23.0 °C. Thermal
status stayed at 0.

The [recount](streams.json) covers the original 50 adjacent pairs and
16 separate transfer challenges. Every in-scope result required the
complete expected answer and reason. On each platform all 116 drafts,
token sequences, selected passages and recalled turns matched that
platform's original records, allowing reuse of the sealed whole-draft
judgments. No draft was left ungraded. The prompt IDs, final responses
and V3 bytes agreed across devices on all 116 cases. Drafts differed
only in case 50. Both drafts gave 25 baskets; both strict replies gave
33. We compared all 180 handset session files, including the other
delivery modes, to the digests taken from the device before removal.

| Measure | Mac | Motorola |
|---|---:|---:|
| Correct in-scope model drafts | 53/100 | 53/100 |
| Complete pairs before verification | 15/50 | 15/50 |
| Correct in-scope responses | 100/100 | 100/100 |
| Complete counterfactual pairs | 50/50 | 50/50 |
| Incorrect approvals | 0 | 0 |
| Correct answers lost | 0 | 0 |
| In-scope deferrals | 0 | 0 |
| Original transfer deferrals reproduced | **4/16** | **4/16** |

The 100 exact results comprise 88 substantive answers and 12 required
qualifications: five conflicts, four unknowns, two missing facts and a
tie. Each platform kept 15 correct drafts and rephrased 38. It replaced
34 unsupported drafts and one omission, and qualified the other 12
unsupported drafts. All 100 verification records, including their source
references, and all 100 saved sessions matched the original trial.

**The original transfer criterion failed on both platforms.** The
historical rule required a matching deferral for every challenge.
IDs 108, 110, 111 and 112 still deferred on an instruction embedded in
the evidence, an invalid date, an invalid clock and incomplete evidence.
On 100–107, 109, 113 and 114, the later reader supplied the requested
values, including 125.5 grams for 0.1255 kg and both 14:17 and $3 for
the combined departure and fare question. On 115 the model correctly
named Lisbon as Portugal's capital. With no supplied evidence, the
reader asked for more information. That cost one correct substantive
answer on transfer, outside the in-scope zero-loss count. We retained
the original scoring rule. These were known examples, with no independent
adjudication of the broader grammar.

Case 112 was the only difference in answer or reason between the live
and standalone readers. The five prompt passages all said 20:05. A sixth
said 19:30. The standalone reader saw both times and identified a conflict.
The live verifier declined because the prompt evidence was incomplete.
On 113 all six passages described the same Iris cabin. There the verifier
accepted the answer. This additional coverage check accounts for the
twelfth change in live transfer behavior versus eleven standalone changes.

Medians over the 116 strict streams on each platform, in nanoseconds:

| Platform | First text | Complete | Retrieval | Reader | Comparison | Native | Residual |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mac | 782687979 | 782730896 | 324358500 | 9000 | 1000 | 782376500 | 442500.5 |
| Motorola | 1686401271 | 1686439354 | 814255115.5 | 35346.5 | 615 | 1682975653.5 | 3225793 |

The median recorded native process peak was 526,295,040 bytes on the
Mac and 517,369,856 bytes on the Motorola. These figures exclude the
separate encoder process. Strict streaming held the draft for checking
and emitted one text event. The [machine-readable summaries](application.json)
and [full stream summary](streams.json) retain the write, status and
ticket measurements separately.

## Recheck the evidence

The [circuit comparisons](README.md#reproduction) run from a checkout.
The application summaries record one physical run. The raw logs, timings,
sessions and input indexes stay in the local `build/cog-to-cogs/` directory.
The [inventory digest](local.sha256) covers `state-redteam-c4202c2/SHA256SUMS`,
which lists 789 files (4,027,360 bytes). The [checker](verify_local.py)
compares the complete list of files as well as every digest. It also
needs the earlier `end-to-end-01a512b/`
recordings and the original `verification/indexes.json` and `verification/inputs/`.

```sh
P=research/cog-to-cogs/predictive_audit
shasum -a 256 -c "$P/inputs.sha256" "$P/audit.sha256" "$P/local.sha256"
python3 -IBS "$P/verify_local.py"
```

The [application summary](application.py) checks the 16 paired cases
against the [prior recordings](../bsuite_redteam/engineering.py) and
recomputes timings. The [stream scorer](streams.py) and [plan](PANEL.md)
were fixed before the additional 200 requests. After collection we
checked client and native clock boundaries, compared the handset files
and counted correct pairs before verification. We also expanded the
application summary to check every model report field, recount retrieval
and memory matches, and include the earlier policy review and bus controls.
The local archive retains the earlier checker. These additions left the
stream scores unchanged. The checker runs without inference or ADB.
