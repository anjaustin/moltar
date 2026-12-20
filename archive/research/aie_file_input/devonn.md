# What the Devonn AIE computed

**December 19, 2026 · Moto G Power 5G (2023), XT2311-4 · MT6855V/AZA · Android 14 `U1TO34.1-157-5`**

The original test changed the coefficients of one stage at a time on **the same two input arrays**. All four jobs used the same hardware frame, detector descriptors and output addresses relative to their allocations. Each completed once. We read the intermediate values as well as the final values. A [subsequent red-team series](red_team.md) traced the actual interrupt inside enqueue, covered every pair of seven-bit input values and tested whether a matching dequeue alone was sufficient.

| Job in [the ledger](evidence/jobs.jsonl) | Mix / spatial weights | AIE counter | Loop 65 digest | Loop 66 digest | Output bytes changed from previous |
|---|---|---:|---|---|---:|
| `network` | default / default | 585 → 586 | `09371398cc72` | `fc3763bb0e29` | — |
| `network-filters` | default / alternate | 586 → 587 | `09371398cc72` | `797416ecf1e9` | 170,187 |
| `network-both` | alternate / alternate | 587 → 588 | `0c2df585d3d3` | `b666446ae435` | 169,290 |
| `network-repeat` | default / default | 588 → 589 | `09371398cc72` | `fc3763bb0e29` | 171,359 |

Digests in tables are SHA-256 prefixes. The first change preserved every byte through loop 65. The second change preserved every byte through loop 64 and changed **125,096** bytes in loop 65. The repeat recovered all **1,717,200** data bytes of the first job. An independent CPU implementation predicted every byte of the three maps for all four cases.

This demonstrates control of two successive computations inside the existing face detector. The test does not change the loop count, route buffers differently, load a new topology or bypass the rest of the detector. Downstream face candidates from a modified job have no useful detection interpretation.

## From vendor library to hardware

1. **Identify the actual implementation.** The installed `libmtkcam_fdvt.so`, `libfeature.face.so` and `camera_fdvt_isp51.ko` matched the [restore archive](../../journal/devonn_aie_file_input_synth.md#build-evidence). The loaded module's GNU build ID was `9256933cf53ada3fb542086eb09b846f029cd7c7`. [The launcher](devonn.py) also pins the installed IMEM allocator and the loaded module's ELF note. The [Motorola ISP 5.1 source](https://github.com/MotorolaMobilityLLC/kernel-mtk/tree/2316d902e6c6b0502a4755e0f0af045d857bedb9/drivers/misc/mediatek/cameraisp/fdvt/5.1) and [related AIE 2.0 loop tables](https://review.ozobot.com/plugins/gitiles/device/ozobot/anvil-kernel/+/226bb8aa6a81c96b790767f1f4bec38c1e48c481/drivers/media/platform/mtk-aie/mtk_aie_drv.c#55) supplied useful comparisons. Neither source establishes the ABI of this particular binary.
2. **Check both sides of the calls.** The face library's callers and the FDVT library's callees agree on the LP64 field accesses used here. The retail `FDVT_BitTrueTest` and `FDVT_DumpDRAMOut` exports were stubs. [The C client](devonn.c) resolves the vendor methods and uses the live IMEM mappings. It asserts the sizes and relevant offsets at compile time and validates every allocation at runtime.
3. **Predict the tables offline.** [An ARM64 emulator](verify_tables.py) runs the pinned library's FDVT initializer, `getInstance`, `init`, `enque`, `waitFrameDone` and `deque`. It supplies simulated allocator, cache, file and ioctl results and checks that the producer asks for one frame, 96 FD loops and three pose loops. It verifies the feature sources and destinations for loops 64–66. It creates no image results and sends no requests to a device. The native setup matched the four initialized configuration hashes, version words `1946050,1929401`, and the 1,090,272-byte factory coefficient buffer.
4. **Run a single real job.** For each invocation, the library initializes the detector and allocates nine buffers. `FDVT_Imem_alloc` provides a tenth buffer for `480×360` YUYV, stride 960. The client validates non-overlap, alignment, sizes, handles and the 32-bit device address range. It brackets CPU access with `DMA_BUF_IOCTL_SYNC`. The factory path keeps all model data unchanged. The programmable paths write only bytes `[326400,331552)` in the client's own coefficient allocation.
5. **Check what ran.** Hash the submitted image and full coefficient buffer, enqueue, wait, dequeue, verify association, and rehash the coefficients. After completion, normalize addresses in a **copy** of the four tables to the emulator's bases, preserving each allocation identity and byte offset. Check the individual hashes and combined digest. Copy the six numeric tensors, free the input and uninitialize before returning success. The host independently packs the requested weights and checks the patch digest. The optional ELF replay reconstructs the full coefficient digest for every record.

| Object | Layout checked on this build |
|---|---|
| `EGNInitInfo` | 28 bytes; maximum input `640×960`, threshold `0xffc0`, maximum pyramid `504×640`, nonsecure, memory type 1 |
| `FDVTConfig` | 184 bytes; mode 0, format 3, three pyramid levels; input device address at byte 64, result pointer at 112 |
| `vector<FDVTConfig>` | 24 bytes; three pointers with preallocated capacity, one frame submitted, exactly one returned |
| FD result | `0x39040` bytes; three `0x13004`-byte levels, total, six pointer slots at `0x39010`; up to 1,024 raw entries per level |
| IMEM prefix | 32 bytes; size, fd, reserved space, CPU address at byte 16, device address at 24 |

The combined table digest in every job was `3a870e3aa4883c2076634563e8a3daee436d26033e9cd2308f5999555a26bed3`. The factory coefficient digest was `ede8cfbb594ba349ad7ed4f500ce2c217f28fb76249c5a7814df04e2c84b119e`. Actual device addresses are never supplied by the host.

## Reading the pyramid and intermediate maps

Each native response is a JSON header, a newline and the following data, with no inter-tensor padding. All samples occupy one byte. The table uses width first; HWC means row, column, channel, with channels adjacent.

| Data | Size | Payload offset | Source in vendor allocation |
|---|---:|---:|---|
| Pyramid 0 | 480×360, 3 planes | 0 | `Imem_RS_Output_hw`, 322,560 bytes reserved per plane |
| Pyramid 1 | 240×180, 3 planes | 518,400 | follows level 0, 161,280 reserved per plane |
| Pyramid 2 | 120×90, 3 planes | 648,000 | follows level 1, 80,640 reserved per plane |
| Loop 64 | 240×180×16 HWC | 680,400 | `Imem_FD_DMA_hw + 0x295800` |
| Loop 65 | 120×90×16 HWC | 1,371,600 | `Imem_FD_DMA_hw + 0x3d0800` |
| Loop 66 | 120×90×16 HWC | 1,544,400 | `Imem_FD_DMA_hw + 0x432f00` |

For the unrotated, neutral-chroma path with level 0 equal in size to the input, each of the three planes at level `k` equals `Y[::2**k, ::2**k]`. A ramp alone could obscure the sampling phase; the chart, impulse and independent patterns also matched. Other scale ratios, chroma transforms and RGB order remain uncharacterized.

Before changing filters, we zeroed the three coefficient blocks on an early chart run. All map bytes became zero, while the pyramid and all 177 raw anchors in that run stayed identical to its factory control. The final adapter's chart has a different prepared YUYV digest and returned 173 anchors. This is why the evidence for computation comes from the actual maps and the input hashes.

## Coefficient layout and single-plane controls

Loops are numbered from zero. For an input channel `i`, output channel `o` and row-major tap `t` in `0..8`, the logical byte index is `j = (16*i + o)*9 + t`. Alternate 16-byte blocks between two read ports. The byte within the layer is:

```text
port   = (j // 16) % 2
offset = port * port_size + 16 * (j // 32) + j % 16
```

| Loop | Input channels | Port 0 / port 1 offsets in `Imem_kernel_hw` | Bytes per port |
|---|---:|---|---:|
| 64 | 3 | `0x4fb00` / `0x4fbf0` | 240 |
| 65 | 16 | `0x4fce0` / `0x50170` | 1,168 |
| 66 | 16 | `0x50600` / `0x50a90` | 1,168 |

Signed weights use two's complement. All unused positions, including the bytes after each port's weights, stay zero. These experiments need no bias. They do not establish how to encode a nonzero native bias. One coefficient of 64 at the start of loop 64 selected the top-left sample `(2x−1,2y−1)` in channel 0. The nine one-tap filters in the full bank independently confirm tap order and zero padding at loop 66.

For the original exact test, put `128+v` at `(4x,4y)` in a neutral frame, with `v ∈ {0,16,…,112}`. Loop 64 uses two center weights of 64 per output to produce `v/8` on sixteen channels at `(2x,2y)`. Loop 65 combines those channels into two copies of `v` after pooling. All other elements are zero. Loop 66 receives `4*w` on each copy so the resulting scale is `w/16`. [The adapter](devonn_adapter.py) now checks both complete input maps and the full output before handing back the raw crop.

On an impulse of 96 the observed center windows were:

```text
identity        blur            asymmetric
 0  0  0         6 12  6         6  0  0
 0 96  0        12 24 12        48 24  0
 0  0  0         6 12  6        12  6  0
```

All **1,372** valid samples in seven `14×14` interiors matched. The full maps also matched a separate scatter implementation, including the response outside the embedded tile. Changing only the filter bank on a full synthetic plane changed **165,434 / 172,800** bytes. The default bank also matched the chart quantized to eight gray levels.

## Two programmable stages

The [two-stage client](network_test.py) accepts two independent planes A and B. Every value `v` from 0 through 127 is representable. For each logical pixel, write the following **luma increments above 128** in the top-left 2×2 part of its 4×4 source block. All remaining luma and chroma stay at 128.

```text
4 * (A // 4)    4 * (A % 4)
4 * (B // 4)    4 * (B % 4)
```

* **Loop 64, fixed encoding.** Select these positions with taps 4, 5, 7 and 8. The weights `96,96,64` on three equal planes sum to 256. With the observed scale of 1/1024 this recovers the digits exactly: six copies of the high digit and two of the low digit for each input. Only even row/even column positions are populated.
* **Loop 65, programmable 1×1 mixtures.** For each input and each hidden channel multiply its coefficient `m` by `[6,6,6,6,4,4,4,4]` on the corresponding eight lanes. The resulting sum is `32*m*high + 8*m*low = 8*m*v`. The native scale of 1/128 gives `m*v/16`. Sparse placement allows the pooled output to retain one value at each logical point. Duplicate each of eight hidden channels into a pair of native lanes.
* **Loop 66, programmable 3×3 filters.** Place `4*w` on each lane of a pair. The native scale of 1/128 again gives `w/16`. The operation indexes taps directly, as in CNN cross-correlation. Values outside the `120×90` plane are zero.

The measured integer model over the tested range is:

```text
Q(s)       = min(127, max(0, floor((s + 8) / 16)))
H[h,y,x]   = Q(M[h,0] * A[y,x] + M[h,1] * B[y,x])
O[c,y,x]   = Q(sum W[c,h,dy,dx] * H[h,y+dy-1,x+dx-1])
                 over h=0..7 and dy,dx=0..2
```

The default network computes two half-wave differences, then sums them to form `|A−B|` before spatial filtering. At `(x=52,y=11)`, the captured input values are 1 and 61. The 16 output bytes are `[1,61,0,60,31,62,0,57,60,45,9,36,13,0,0,4]`: the difference is 60 and its 3×3 blur is 45. Both inputs contain all 128 levels. The mean has 5,412 half-integer cases; the sum exceeds 127 at 5,370 locations. This distinguishes rounding and saturation from simple truncation. The tests do not establish accumulator widths or behavior outside the accepted bounds.

## Factory controls, provenance and timing

The default image adapter prepares a `640×480` RGB canvas, converts to luma and resizes to `480×360`. The saved [ITS scene2_a](https://android.googlesource.com/platform/cts/+/ba4e27a1b61d09d46e50cc10103a784c80c2ff93/apps/CameraITS/tests/scene2_a/scene2_a.png) returned `[0,125,48]` raw anchors by level. We retained positive scores and used greedy host suppression at intersection-over-union above 0.35. Resulting `[left,top,right,bottom)` boxes in canvas coordinates were `[50,146,184,302]`, `[232,141,376,318]`, `[448,154,587,320]`. Gray returned `[0,0,0]`. This is a fixture check; vendor-equivalent merging, calibrated scores and broader detection quality remain open.

The [ledger](evidence/jobs.jsonl) records all 16 final jobs in order. Fourteen `.bin.gz` files contain the original client replies for synthetic inputs, including gray. `capture_sha256` covers the uncompressed JSON line, newline and data; `readback_sha256` covers only the data. `input_sha256` covers the prepared RGB canvas for factory jobs, the full embedded logical plane for single-plane jobs and both concatenated planes for the two-stage jobs. `yuyv_sha256` covers the actual submitted frame. The two chart jobs retain digests and raw anchors, omitting the chart-derived images and maps. With the original fixture, replay regenerates the factory pyramid and programmable chart output for comparison with their recorded digests. The records are measurements from the client, without remote attestation.

| Artifact | SHA-256 for this run |
|---|---|
| `devonn.c` | `2342fc8a4e971cbd01f52fbc7d6467491752462b9bfd1f26a34795a4b70ce429` |
| arm64 client, NDK r27d / API 34 | `f3df99918b3c4fcb3c4809999ecf0dae22838a4c3a11981579fa82517999a3bd` |
| Original ITS PNG | `cf19e2a0a6c01b71f887c34475e920ebb6fc961b49a4c2bcbbf4e9f4a764fdb8` |
| `evidence/jobs.jsonl` | `4d500e15a1deec975eebfc294104efc813cbf10f03b5a8713f2df1183d53aa80` |

The median device `CLOCK_MONOTONIC` interval from immediately before enqueue through dequeue was **12.644 ms** (range 12.103–13.152 ms, 16 jobs). This includes the vendor queue and the whole detector schedule. It excludes process launch, initialization, ADB transport, hashing outside that interval, readback and CPU validation. It cannot give isolated convolution throughput, sustained frame rate, acceleration over a CPU, or energy per operation.

## Completion and recovery limits

The client uses `waitFrameDone(1,1000)` and requires a successful dequeue of one frame with the submitted input, dimensions, format and result pointers. It checks FDVT module references at 0 before init, 2 for the one open, and 0 after release. The sum over all eight CPU counters for `GICv3 213 Level aie` increased by exactly one per job, **575 → 591** in the final sequence. The adapter's `pid:submitted_ns` is a correlation key for the single submission in that process. The driver supplies no independent sequence number here. The interrupt counter is system-wide; idle and reference checks matter.

An early setup-only run exposed a destructor-order failure in the lazy IMEM singleton. The client now explicitly frees and uninitializes before exit handlers run. A failed first wait permits one further 3,000 ms wait for draining; a late success still fails the test. Two unsuccessful waits lead to `pause()` with mappings held. There is no verified cancellation method or guarantee that a disconnected ADB session preserves the remote process. Stop the series and inspect device ownership if completion is unconfirmed. No wait failed in the recorded series.

After the final job the phone answered ADB, boot completion was 1, SELinux was enforcing, the camera HAL process remained present, FDVT and camera ISP reference counts were both zero, battery temperature was 24°C, and no temporary client directory remained. A fresh Camera2 capture was outside this check.
