# Devonn AIE file input: decision points

1. **Observed:** The front camera detects a face in live `SIMPLE` preview. Rear YUV reprocessing accepts modified same-session pixels. Neither test ties a saved image to the AIE.
2. **Observed:** `/dev/camera-fdvt` is restricted on the `U1TO34.1-157-5` retail build. The visible `/dev/video*` nodes are codecs, so a generic V4L2 file runner would address the wrong engine.
3. **Observed:** The published ISP 5.1 driver accepts image buffers and takes references to the detector's configuration buffers. Having the kernel header is insufficient to assemble a known-good job.
4. **Observed:** The phone lists `libmtkcam_fdvt.so` and `libfeature.face.so` under its MT6855 vendor library directory. The production shell cannot read their targets. The same-build Comcast restore archive offers an independent route to inspect the shipped artifacts offline.
5. **Candidate:** Reuse the matching vendor face stack behind a development component. This depends on an actual call and ownership contract, supported access and a working baseline model.
6. **Candidate:** Assemble a raw driver job. This adds descriptor/model and recovery requirements and gives no advantage if the vendor library already owns those jobs.
7. **Design boundary:** Decode, orient, resize and identify input bytes on the host. Keep native format, allocator, cache/fence ownership and engine setup tied to the verified device interface. A stable host pixel layout need not predict the device's layout.
8. **Evidence boundary:** Compare the checked face result with a blank control. Require a build and request match, plus an AIE-specific completion and returned result for the same device job. A host timeout cannot establish that device buffers were released.
