# Could the Devonn result have come from something else?

**December 19, 2026 · XT2311-4 · Android 14 `U1TO34.1-157-5`**

The strongest evidence for two programmable stages is a change that **preserved the final answer**. We reordered eight hidden channels and changed the next layer to read them in the new order. Exactly 170,474 of the 172,800 hidden bytes changed. All 172,800 final bytes stayed identical. Changing one spatial coefficient instead left the hidden map identical and changed 9,314 bytes in just the requested output channel. Both results matched predictions made before submitting the frames.

The claim that survived is specific: **the MediaTek AIE path on this phone executed the two programmed computations within the factory detector schedule**. The evidence includes the measured tensors, the untouched [native client](devonn.c), the matched vendor library and independent kernel events. It relies on the integrity of the test phone and host. No record provides hardware attestation or identifies a particular circuit for each multiplication.

## How the first checks could be fooled

Offline fault injection found the following gaps. No malformed frame, descriptor or ioctl was sent to the handset.

| Fault | What passed before | What the tools now check |
|---|---|---|
| Flip a byte outside the `14×14` crop or in a spare channel, then recompute the payload hash | The small live convolution test still passed. | The adapter compares all 172,800 loop-66 bytes with a [scatter reference](filter_reference.py) before extracting the crop. The caller checks all six map digests and the combined payload digest for this test. |
| Supply the correct crop from a CPU implementation and claim FDVT completion | The generic JSON checks accepted the result without a native record. | Selecting the Devonn build or signal requires both, a matching native record, actual request and configuration fields, consistent evidence and fresh interrupt readings outside the adapter. |
| Relabel a valid capture with a fresh request ID | The native echo matched. | The launcher and adapter caller each sample the system counter around execution. An unchanged counter, an extra interrupt or stale counts fail. |
| Substitute another well-formed full coefficient digest while preserving the patch digest | The host accepted it for programmed runs. | The host checks the patch against the supplied weights and the full digest against pinned records for known patches. For a new patch, set `AIE_FDVT_LIB` for an independent full-buffer check. Without it the host can predict only the patch; the native client still checks the initial factory buffer and pre/post consistency. |
| Claim a one-nanosecond job | Timestamps were ordered. | The launcher rejects durations below 1 ms or longer than the enclosing invocation. The lower limit is a conservative sanity check for this measured ~12 ms schedule. The traced series also has kernel timestamps. |

The original [16-job ledger](evidence/jobs.jsonl) and raw captures were preserved. The earlier offline replay already checked the complete small-test maps. The weaknesses above affected what a **new** result could pass. Of the original 2,419,200 final bytes, 1,436,494 (59.4%) were zero, in part because the small tests used only a tile and one channel. The new base case has 11,852 zeros (6.86%). Byte totals include controls, repeated inputs, duplicated hidden lanes and correlated neighbors; they are coverage counts, not independent statistical trials.

## Seven predicted jobs, two setup controls

We froze the [predictions](evidence/predictions.json) for a fresh seed, `277005190725510162425131391401568604815`, before the first challenge submission. SHA-256: `a404baad3d282cae635a61fb922096548f9dc6ff7959f18796def542e584246d`. The digest prefix and intervention counts were recorded before the run. The file has no independent timestamp. It binds the reviewed arm64 binary, each input and weight message (excluding the fresh request ID), YUYV frame, packed weights, full coefficient allocation, two final maps and entire payload.

The [independent implementation](challenge.py) uses matrix products, sliding windows, quotient/remainder rounding and an array transpose for the two coefficient ports. The original [scalar model](network_test.py) uses explicit taps and padded rows. Both matched the seven captures. Only the inputs, logical weights and request ID went to the client. Each case ran in its own process.

| Case | AIE count | Changed loop-65 bytes vs. base | Changed loop-66 bytes vs. base | Observation |
|---|---:|---:|---:|---|
| Setup before | 591 → 591 | — | — | Allocated, initialized and released without a frame |
| `base` | 591 → 592 | — | — | 160,948 nonzero output bytes |
| `one-tap` | 592 → 593 | 0 | 9,314 | One logical weight `0 → +1` on hidden channel 5, bottom-left tap, output 12. Two weight bytes changed because lanes are paired. |
| `one-bit` | 593 → 594 | 14 | 58 | A at `(61,43)` changed from 15 to 79. All nine affected pixels were in its 3×3 neighborhood. |
| `permute` | 594 → 595 | 170,474 | 0 | Reindexed both the mixture rows and the input channels of the filters |
| `other-pairs` | 595 → 596 | 166,596 | 162,534 | Second set of ordered A,B pairs, same weights |
| `zero-mix` | 596 → 597 | 160,304 | 160,948 | Both maps entirely zero; pyramid and loop 64 unchanged |
| `repeat` | 597 → 598 | 0 | 0 | Recovered every one of the 1,717,200 base payload bytes after the zero control |
| Setup after | 598 → 598 | — | — | Again no enqueue or interrupt |

The two input sets jointly exercised **all 16,384 ordered pairs** of seven-bit values. We checked those pairs in the measured output, alongside the rectified difference, saturated sum and identity copies of each hidden channel. This covers the pointwise input domain for these weights. It leaves many possible 3×3 neighborhoods and coefficient combinations untested.

All 12,020,400 payload bytes matched, including 1,209,600 final output bytes. Several relationships also hold directly between the captures. For example, increasing the bottom-left tap raised only channel 12, with no change on the bottom row or left edge. Away from clipping, each change was the floor or ceiling of the measured lower-left hidden neighbor divided by 16. The one-bit intervention flipped the same bit at one location in each of the nine pyramid planes and changed six encoding bytes at one point in loop 64.

### Could simpler arithmetic give the same answer?

These are mismatches out of 172,800 **base** output bytes. Alternatives that change only the last stage use the measured hidden map. The comparisons were made during the audit; the pre-run file contains the positive predictions.

| Alternative | Wrong bytes |
|---|---:|
| Return zeros | 160,948 |
| Swap input planes | 154,631 |
| Discard negative spatial weights | 75,420 |
| Rotate the kernels 180° | 62,911 |
| Combine both linear operations and round and clamp only at the end | 55,828 |
| Truncate the final division | 32,539 |
| Omit upper saturation in the final stage | 5,382 |
| Round final ties to even | 2,074 |
| [Measured two-stage model](devonn.md#two-programmable-stages) | **0** |

## Could software have supplied the maps?

**A matching dequeue is insufficient.** The [ARM64 emulator](verify_tables.py) ran the pinned vendor library with each challenge input and coefficient patch. It simulated successful kernel calls, returned the submitted metadata on dequeue and performed no hardware writes. The library reported successful enqueue, wait and matching dequeue. Its enqueue path cleared the entire 1,693,440-byte resizer allocation. The 18,785,280-byte feature allocation retained the `0xa5` sentinel throughout the two inspections, at the enqueue ioctl and after dequeue. The user-space path under those simulated conditions produced none of the observed features. The allocator, cache calls and kernel behavior were simulated; this control cannot rule out every branch of the live stack.

**The interrupt arrived during enqueue.** The launcher independently read `/proc/interrupts` before and after each invocation. A private tracefs instance used `mono` time and recorded just IRQ 120 (`GICv3 213 Level aie`), the marked client thread's `ioctl` entry/exit and its scheduler switches. All 1,766 filtered events fit in the buffers. In every submitted frame the thread switched out in state `D` during the enqueue ioctl, the kernel handled exactly one AIE interrupt, and only then did the thread resume. The separate wait and dequeue calls followed. The median off-CPU interval was **11.826 ms**. This interval includes scheduling delays and portions of the complete detector job.

For example, the [base trace](evidence/traces.txt#L286-L299) shows:

| Monotonic seconds | Event |
|---:|---|
| 118629.485422 | Client 5639 entered enqueue `c0104e09` |
| 118629.485475 | Client switched out, state `D` |
| 118629.497390 | CPU 0 entered IRQ 120, name `aie` |
| 118629.497434 | Handler reported `handled` |
| 118629.497495 | Client resumed |
| 118629.497569 | Enqueue returned success |
| 118629.498000 | Entered wait `40204e05` |
| 118629.498132 | Entered dequeue `c0104e0c` |

This rules out a busy loop in the submitting thread during the long interval. It cannot exclude work before or after that interval, another processor, another thread or an untrusted kernel. The interrupt is global and carries no tensor digest. A dishonest operator who can substitute the client, run a dummy hardware job and fabricate records remains outside the trust model.

## Offline inspection

From `research/aie_file_input/`:

```sh
python3 audit.py
python3 -m pip install numpy==2.0.2
python3 audit.py --arithmetic
# Optional: with the matched library, Unicorn and pyelftools installed
python3 audit.py --elf /path/to/libmtkcam_fdvt.so
```

The first command uses the standard library. It checks the prediction digest, raw replies, trace event counts, identities, command order, interrupt timing, setup controls and continuity. `--arithmetic` recomputes all tensors and the alternative models. `--elf` adds independent reconstruction of the entire coefficient buffer and the simulated no-hardware controls. The [regression suite](test_devonn.py) also changes event order, PID, completion status and numeric data offline to test rejection.

* [challenge.xz](evidence/challenge.xz) is the concatenation of nine unmodified native replies in table order, compressed as one XZ stream. Each starts with a JSON line. The two setup replies have no binary body; each frame has exactly 1,717,200 data bytes in the [documented order](devonn.md#reading-the-pyramid-and-intermediate-maps).
* [traces.txt](evidence/traces.txt) has a JSON comment per invocation with both external counts and the hashes of its uncompressed reply and original trace. Each following row has monotonic seconds, CPU, client PID or `-`, and event. `in` and `out STATE` describe the client. `sys_enter 29` retains hexadecimal fd and command only; `sys_exit 29` retains the return value. The export drops addresses and unrelated process details. The raw trace hashes are provenance references; the replay checks the exported event file itself.
* SHA-256: `challenge.xz` `c9b440d5156a6ffd4b81f5f9ae852e2ac2ca996d1591f2a2b60353326860d12d`; `traces.txt` `f2355dfb50e65f0d1f4493f0a134b57ef9403e2bd5240e30bd23e509db8b0b4a`. [Original build digests](devonn.md#factory-controls-provenance-and-timing) apply to both series.

All new hardware jobs used the original binary, unchanged descriptors and bounded inputs. All seven completed on the first wait. Afterward both camera module reference counts were zero, the phone was responsive, SELinux was enforcing, the global tracer was off and no test client directories or private trace instances remained. The [unresolved cancellation risk](devonn.md#completion-and-recovery-limits) still rules out treating this as a reliable unattended service.
