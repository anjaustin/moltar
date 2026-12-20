# Devonn AIE file input: build and test record

**December 19, 2026: all three experiments passed.** A camera-independent client submitted saved and synthetic frames on the Moto, read the pyramid and three intermediate maps, and changed the arithmetic of two consecutive convolution stages with its own coefficients. [Reproduce or replay](../research/aie_file_input/README.md) · [Layouts, arithmetic and measurements](../research/aie_file_input/devonn.md) · [16 final hardware jobs](../research/aie_file_input/evidence/jobs.jsonl)

## Build evidence

The live phone is XT2311-4, `devonn`, `U1TO34.1-157-5`, with system fingerprint `motorola/devonn_g_sys/devonn:14/U1TO34.1-157-5/2804ae-5eee1:user/release-keys`. The [Comcast restore archive](https://mirrors.lolinet.com/firmware/lenomola/2023/devonn/official/Comcast/XT2311-3_DEVONN_COMCAST_14_U1TO34.1-157-5_subsidy-COMCAST_regulatory-DEFAULT_cid50_CFC.xml.zip) has XT2311-3 in its filename, but its system and vendor fingerprints match the phone and its `boot.img`, `vendor_boot.img`, `dtbo.img` and `vbmeta.img` match the saved originals byte for byte by SHA-256.

| Archived artifact | Evidence |
| --- | --- |
| `vendor/lib64/mt6855/libfeature.face.so` | Depends on `libmtkcam_fdvt.so` and imports the FDVT stream factory. Exports the `halFDVT52` hardware detection and callback methods and the `halFDVT50Base` init, per-frame and result methods. ELF build ID `82d3f8adf8961654eb9274a8e69bf90f`. |
| `vendor/lib64/mt6855/libmtkcam_fdvt.so` | Contains `/dev/camera-fdvt`, `EgnStream<FDVTConfig>`, enqueue/dequeue, and detector buffer setup. Its init calls the routine that copies baked-in data into work buffers. ELF build ID `01349e6ebc2089d960448af785e7de50`. |
| `vendor_dlkm/lib/modules/camera_fdvt_isp51.ko` | Archived module has release family `5.10.205`, source stamp `g8a962acb80d8-dirty`, and GNU build ID `9256933cf53ada3fb542086eb09b846f029cd7c7`. This identifies the module in the restore archive, independently of Motorola's later public source tag. |

**Live verification:** The ordinary ADB shell was UID 2000. The existing `su` returned UID 0 in `u:r:magisk:s0` with SELinux enforcing and read/write access to `/dev/camera-fdvt`. All three installed files matched their archived SHA-256 digests, and the loaded module's ELF build ID matched the archive. The device linker resolved both libraries' dependencies. The root IRQ inventory exposed `GICv3 213 Level aie`. The earlier Camera2 traces lack this event; the direct client measured it at submission and dequeue. The matching archive identifies the shipped artifacts independently of Motorola's public source tag.

## Initial Android buffer experiment

Run `file-buffer-e9c798c981` used the [Android ITS chart](https://android.googlesource.com/platform/cts/+/ba4e27a1b61d09d46e50cc10103a784c80c2ff93/apps/CameraITS/tests/scene2_a/scene2_a.png) and an equal-sized gray control. For each `640x480` image, a temporary app wrote luma and neutral chroma through Android's `ImageWriter`, read the paired `ImageReader` result, verified the timestamp and all three planes, and acquired the `HardwareBuffer`. Both frame digests matched host values. The returned format was `35` (`YUV_420_888`); Y and UV row stride were 640 bytes and the UV pixel stride was 2. The phone remained responsive with SELinux enforcing, and the temporary package was removed.

That established camera-free transport. The native experiment below instead allocates its own packed YUYV frame with the installed IMEM library. It makes no claim that FDVT can import the earlier Android `HardwareBuffer`.

## Device-side integration

The installed `libmtkcam_fdvt.so` supplies the detector data during initialization. The native client reuses its allocator, frame setup, enqueue, wait, dequeue and release methods. Offline ARM64 emulation with simulated allocations and ioctls reproduced the four configuration tables and full factory coefficient buffer. The first setup-only exercise exposed an IMEM destructor ordering fault; explicit release before process exit fixed it.

The first direct gray job advanced `aie` 539 → 540 with zero candidates. A saved chart advanced it 540 → 541 with 177 candidates. With all coefficient bytes for loops 64–66 set to zero, the same prepared chart returned identical candidates and pyramid data, while all three intermediate maps became zero. A single weight then selected a specific source pixel and output channel. These controls separated layer arithmetic from final detector decisions.

## Original 16-job run

- **Seven small tests:** 1,372/1,372 interior samples matched identity, blur and asymmetric cross-correlation. Repeating the first identity recovered the whole readback.
- **Three filter banks:** 16 simultaneous signed filters on a full `120×90` plane. An alternate bank changed 165,434 of 172,800 output bytes. The original bank also matched on the saved chart.
- **Four two-stage tests:** two 7-bit inputs, eight programmable pointwise mixtures, then sixteen 3×3 outputs. Changing only loop 66 preserved the hidden map. Changing only loop 65 then changed both maps. Restoring both recovered the original readback. Each full map matched the CPU model.
- **Two factory controls:** the final RGB-to-YUYV adapter produced a different prepared chart digest from the early trial. It returned 173 raw anchors, reduced to three expected boxes by host suppression. Uniform gray returned none.

This series had one successful wait, one matching dequeue and one dedicated `aie` interrupt per job (575 → 591), a constant normalized configuration digest, and zero driver references after teardown. All 2,419,200 loop-66 bytes across the fourteen programmable jobs matched. The phone remained responsive and no temporary deployment was left. We have no verified cancellation procedure after two failed waits. The experiment keeps the factory topology and does not establish independent stage timing, energy savings or arbitrary graph loading.

## Red-team follow-up

The original small live tests accepted corruption outside the crop. The generic adapter accepted a CPU-produced answer with plausible completion text. The archived measurements survived full-map replay. We added checks on the full map and native record, fresh counter readings around the executable, and [seven predicted jobs bracketed by setup controls](../research/aie_file_input/red_team.md). The submitting thread was asleep inside enqueue for each AIE interrupt (591 → 598). A mocked successful wait and matching dequeue in the offline vendor emulator produced no map data. Hardware attribution rests on the combined observations.

[Initial notes](devonn_aie_file_input_raw.md) · [Decision points](devonn_aie_file_input_nodes.md) · [Implementation boundary](devonn_aie_file_input_reflect.md) · [Verification](devonn_aie_file_input_turbo.md)
