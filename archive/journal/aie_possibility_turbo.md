# AIE possibility space — TURBOCHARGER

The verification pass used saved Moto traces, an idle power-counter query on the handset, and a Mac-side detector proxy over public test images. The proxy and the scheduling model test ideas for the pipeline; they provide no AIE accuracy, latency, or energy measurements.

## Cycle 1 — Can Camera2 `OFF` be the no-detector baseline?

**Test.** Reanalyzed the controlled, face-present front-camera trace `aie-01e10410ac`. Counted starts of two vendor trace slices wholly or partly within each completed application phase. Counts are marker instances, independent of how many completed captures the app sampled.

| Phase | Sampled Camera2 frames with a face | `FDVT waitIrq` starts | `METINDEX_fd_core.GetResult` starts | Wait starts/s |
|---|---:|---:|---:|---:|
| `OFF` before | 0/36 | 72 | 36 | 18.3 |
| `SIMPLE` | 36/36 | 80 | 40 | 19.9 |
| `OFF` after | 0/36 | 44 | 40 | 11.0 |

Both markers came from PID 1388, `camerahalserver` on this boot. The same trace contains overlap detection, sort and merge stages. In the previous no-face rear/front run `aie-be1252c2f4`, median wait spacing was about 100 ms in both modes. In the face-present run, 36/40/4 of the within-phase gaps were shorter than 25 ms. Counts and durations clearly measure something richer than one wait per app frame. They cannot identify which waits succeeded, which mode/path generated each wait, or which result an individual Camera2 frame consumed.

**Model.** `CaptureResult(STATISTICS_FACES)` and `vendor-wait/postprocess markers` are distinct observations. For a proof of execution, add an explicit association:

```text
source frame or file digest
  -> submitted job identifier and mode
  -> successful FDVT-specific completion for that job
  -> decoded result from that job
  -> optional association back to a Camera2 frame
```

**Refine.** Use `OFF` as a metadata control. Use an idle/no-submit condition alongside a matched native run for the hardware control. Compare stock workloads by measured end-to-end behavior; do not subtract the `OFF` marker count to infer hardware throughput or power.

## Cycle 2 — Can an atlas replace a grid of single jobs?

**Test.** Cropped the three vertical portraits from the pinned [Android ITS `scene2_a.png`](https://android.googlesource.com/platform/cts/+/ba4e27a1b61d09d46e50cc10103a784c80c2ff93/apps/CameraITS/tests/scene2_a/scene2_a.png) (x ranges `[0,668)`, `[668,1334)`, `[1334,2000)`). Made `640×480` RGB images by scaling the strips to 350 or 130 pixels high and centering on gray. Each portrait was detected alone at both sizes. Packed the same inputs in row-major order into a `640×480` canvas using aspect-fit and an 8-pixel margin per tile edge, cycling the three portraits. Ran Apple Vision `VNDetectFaceRectanglesRequest`, revision 3, on macOS 26.7.3. A match had to cover the annotated interior point of the face and stay in the correct tile. The blank control had no boxes.

| Atlas | Faces projected from larger sources | Faces projected from smaller sources |
|---|---:|---:|
| 2×1 | 2/2 | 2/2 |
| 2×2 | 4/4 | 3/4 |
| 3×3 | 9/9 | 0/9 |
| 4×4 | 16/16 | 0/16 |
| 5×5 | 22/25 | 0/25 |
| 6×6 | 0/36 | 0/36 |

Removing the 2×2 gutter did not rescue the missing smaller face. Isolating the four smaller tiles one at a time, in place on the same gray canvas, recovered 4/4. The previously missed upper-right tile was byte-identical both ways. Repeating each portrait in all four positions yielded 4/4, 2/4 and 4/4 for the three source portraits. A single very small tile placed as in the 6×6 layout also missed. There is a scale limit in this proxy, plus a context/placement effect that a width threshold alone did not explain. Three repeated portraits are a stress fixture, not a population sample.

**Model.** With per-tile frame size `w × h`, gutter `g` on each side, and source size `W × H`, the nominal scale is `s = min((w-2g)/W, (h-2g)/H)`. Round resized dimensions first, then record the actual two scales and offsets for inverse mapping. On every constituent tile, compare the mapped input-space result with that input's standalone result *and with labels*. An energy or throughput win must survive composition, transfer, inverse mapping, rechecks and any batch-fill delay. A detector's internal resize can impose a second scale limit.

**Refine.** Test `2×1` on controlled, already localized crops first. Use held-out scenes, swap positions, include blank neighbors, and compare boxes in the source image. Empty tiles cannot be distinguished from missed faces by the atlas alone; a broad gallery scan needs independent audits or a separate higher-recall path. Discard `maximum tiles` as an optimization target.

## Cycle 3 — Which queues and counters are worth optimizing?

**Test.** A deterministic overload model sent a frame every 100 ms to a single non-preemptible worker taking 140 ms per job for 10 seconds. Both FIFO and one latest-waiting slot completed 71 jobs. The p95 result age rose to 2,820 ms for FIFO versus 220 ms with the latest slot; the last completed frames were captured at 7,000 and 9,800 ms, respectively. In a separate phase sweep for a perfect point-sampled detector, a 60 ms event passed a one-hit gate in 60/100 phases at 100 ms cadence, and 60/300 at 300 ms cadence. A two-consecutive-hit gate missed every one of those short events. These are hypothetical timing inputs, not measured worker times on the Moto.

**Test.** A 4.5-second idle `android.power` trace on `U1TO34.1-157-5`, with `collect_power_rails` enabled and 250 ms battery polling, returned 19 samples each for battery capacity, charge and current, plus `power_rail_empty_packet`. The device reported external power, full charge, and fixed charge across the trace. This validates a whole-device counter path on this setup but supplies no AIE-rail data or battery-drain measurement for a workload. [Perfetto's power docs](https://perfetto.dev/docs/data-sources/battery-counters) describe the battery/rail distinction.

**Model.** Live work uses `one running + at most one replaceable waiting frame`; never recycle a buffer for a running job. Archive work uses bounded backpressure instead of dropping sources. Choose the required event duration and result deadline alongside frame rate. For a downstream pipeline, with gate cost `G`, conditional fraction `p`, triggered work `C`, and rescanning a fraction `s` of the rest at full cost `F`, the simple serial-work model is:

```text
gated mean work/frame = G + p*C + (1-p)*s*F
benefit               = F - gated mean work/frame
```

For illustration with `G=2`, `F=12`, `s=0.1`, `p=0.3` and `C=6` ms, the gated mean is 4.64 ms. If every frame triggers and the crops together cost 12 ms, it is 14 ms. Measure overlap, copies, power and accuracy separately. A periodic rescue pass also does not guarantee catching the short events that fall between passes.

**Refine.** Keep interactive and archive queue policies separate. Use an identical camera/screen/thermal setup and alternate workload arms for energy measurement; measure a discharging device or use a calibrated external meter under controlled power conditions. Report system energy at matched output quality. Do not plan around an AIE-only rail on this Moto.

## What survives

- A live app can use box metadata now and can benefit by scheduling downstream work, regardless of which block supplied any one Camera2 result.
- File input is still the highest-value hardware experiment. The earlier buffer proof and matching vendor library remove two unknowns; the supported FDVT interface and successful per-job completion remain.
- Compare small, controlled atlases with serial baselines before changing the native detector. Keep conditional crops, pose and alternate weights as separate experiments.
- The [MT8188 v8 test report](https://lore-kernel.gnuweeb.org/linux-media/20261216103924.1202381-1-justin.yeh@mediatek.com/) independently illustrates important architecture constraints: one hardware job at a time despite queued requests, installed firmware assets, and runtime power residency. Its **100 ms autosuspend** and reported FD result belong to that proposal and board, not the Moto.
