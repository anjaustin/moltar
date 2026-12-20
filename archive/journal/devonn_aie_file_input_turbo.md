# Devonn AIE file input: verification

**Follow-up:** The matched native path has since passed the [hardware tests](devonn_aie_file_input_synth.md#original-16-job-run) and [red-team follow-up](devonn_aie_file_input_synth.md#red-team-follow-up). These were the initial checks before the first submission.

- **Separate model bundle assumption:** The build-matched `libmtkcam_fdvt.so` shows `FdvtDrvImp::init` calling `FDVT_copyInputDataToBuffer`. The copy routine reads baked-in data from the library's read-only segment, including data copied into the per-loop kernel buffers arranged by the library. `FDVT_configNetwork` and the YUV/resize configuration code are also present. A new client can aim to reuse the vendor's baseline rather than source a separate model bundle; this does not document a way to replace it.
- **A native call from a retail app assumption:** The archive establishes which libraries to target. The live `user` build still denies shell access to the private node and library targets. The visible Motorola ImageTuning service implements tuning-file session methods, with no FDVT submission method found in the inspected exports. A matching header alone would not grant device access.
- **Transport layout versus native layout:** The saved chart and an independent gray control both made it into ordinary YUV hardware buffers on the actual phone. All Y, U and V samples matched after round-trip, and independent host computations matched both luma digests. The observed Android layout is not an FDVT DMA mapping contract.
- **Stale, fallback and missing-result cases:** A local stand-in validated RGB bytes and the request envelope. It passed the three-face and empty results and was rejected for stale ID, mismatched digest, a generic wait source, mismatched completion job, mismatched result job, software backend, invalid bounds, wrong location and false positives. A delayed response stopped at the host timeout with device ownership reported as unknown. No synthetic result was counted as hardware execution.

```text
saved PNG/JPEG -> bounded RGB bytes -> Android YUV buffer (phone-verified)
                          \
                           -> IMEM YUYV -> FDVT job (subsequently verified)
                                 <- result + job-correlated completion
```

The Android buffer round-trip proves a source can exist without a camera session. The later adapter used the vendor allocator and validated each direct job and its teardown independently.
