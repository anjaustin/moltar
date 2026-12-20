# AIE possibility space — REFLECT

**Core insight:** The AIE gets most interesting when a face box decides what the rest of the machine does with its next millisecond.

A face detector is valuable even if its weights never change: it reduces a big pixel problem to a few choices about where to look, when to keep working, and which expensive computation to dispatch. Those choices can be made with live Camera2 metadata today. Direct file input makes the same idea testable under controlled conditions and makes a wider set of inputs possible. Model access is a different lever; it is a poor prerequisite for discovering whether the first two pay off.

## Where the possibilities expand

| Move | What it might buy | What would break the idea |
|---|---|---|
| **A camera you can play:** move a head left/right across notes, use face area as a coarse proximity cue, and use multiple boxes as voices or stage lights. | A demo with almost no payload: just position, size, confidence and time. With stable tracks it becomes an instrument rather than a slideshow. | Face area is affected by pose, focal length and crop; crossings can swap voices; repeated threshold flicker can retrigger notes. A box-rate test is not an end-to-end timing test. |
| **An editor with a follow spot:** frame a group, hold focus on an existing subject, or choose the best burst frame by checking sharpness inside its face boxes. | The expensive logic runs on a few regions. No new native mode required for framing, and sharpness work is easy to compare with a full-frame baseline. | Late metadata paired with the wrong preview looks like a laggy camera. Zoom, stream crop, rotation and mirror can all masquerade as detector error. |
| **A selective compute pipeline:** use proposals to dispatch detail work only on relevant frames or crops, e.g. a local landmark model, portrait effect, or denoiser. | The same box can reduce GPU work, CPU copies and retained pixels. Use a periodic whole-frame check when missing a face is costly. | Downstream work must actually be conditional or scale with crop area. A fixed-input model per crop can become more expensive than one full-frame model. |
| **A face darkroom:** compare an image at different scales, orientations, illumination and chroma; map boxes back to the original. Then use coarse-to-fine crops where broad scans miss faces. | Direct measurement of the useful envelope; deterministic reproducers for a failure, with simple control inputs and no lens/exposure confounds. | Extra passes may cost more than a stronger reference detector. A detector that rescues one fixture may fail on a larger, varied set. |
| **Contact sheets:** pack stills or crops into one input image. A temporal strip of successive frames can do the same for offline review. | Amortize preparation that is fixed per job and reduce submissions while exploiting the detector's multiscale behavior. | Small faces shrink below the detection floor, context and suppression change, output caps are shared, and retry costs erase speedup. Waiting for a live batch also increases age at output. |
| **Pose as a new control axis:** use coarse, validated head orientation for a virtual puppet; reserve dense landmarks or gaze-like controls for a separately tested model. | A dimension that boxes alone cannot carry, without asking an accelerator to do generic inference. | Related headers, symbols and newer chips do not prove an accessible, calibrated Moto pose mode. Never derive gaze from confidence or box motion. |
| **Separate stages or new assets:** compare native crop/resize/color conversion, alternate same-schedule weights, and an alternate graph as three distinct investigations. | Maybe a fused path saves bandwidth; maybe an official alternate model shifts the task without a second network. | The public Genio diagram shows on-engine linkage, not an externally accessible intermediate, and Devonn's setup uses built-in data. Until a matched supported interface demonstrates one of these operations, it is a research bet. |

## Tensions resolved

1. **Product utility versus attribution (1, 2, 12).** Make the live consumer useful without making it the proof of hardware. Label its source Camera2. Prove direct FDVT separately using a saved input, submission ID, successful hardware completion and the result returned for that same job. Preserve the original evidence when adapting both to the same box format.
2. **More accelerator use versus more value (6–10).** Start with the system the user experiences: correct proposals/events per second and usable latency or energy, with workload quality held fixed. A quiet scene is the best case for a gate and the worst case for claiming raw TOPS. Crowded scenes and cold starts decide whether the win persists.
3. **Repeatability versus access (3–5, 11).** Keep the stock signal and host fixture infrastructure usable while the adapter is pursued. For architectural research, a confirmed reference board can be more valuable than another evening guessing a Devonn ABI. The board gets its own results column, not inherited capabilities.
4. **More controls versus fewer unknowns (4, 5, 9).** Stable image submission is one experiment; mode discovery, transforms, batching and alternate native assets each become separate experiments after it. Reuse the baseline to isolate one change at a time.

## Assumptions to attack

- Does `OFF` correspond to less vendor activity? Can any recorded marker safely serve as a job-rate or energy measure?
- Will a modest atlas preserve every known face and its location? Can one badly scaled input spoil an otherwise sensible pack?
- If the live consumer samples every Nth frame, what happens to events that last less than that interval? What stale result can appear when a queue builds up?
- Can the actual Moto expose a power rail for imaging, or only coarse whole-device counters? Can we measure while the battery isn't charging?
- Is a boxed face cheap enough with a current mobile CPU/GPU detector that the file-input engineering would buy no end-to-end improvement? [BlazeFace](https://arxiv.org/abs/1907.05047) is evidence for a strong baseline category; its flagship-device headline is not a Moto measurement.
