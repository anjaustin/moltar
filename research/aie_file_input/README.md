# Programmable convolution on the Moto's MediaTek AIE

On a Moto G Power 5G (2023), XT2311-4 `devonn`, **two consecutive convolution stages ran with our coefficients**. Two independent `120×90` inputs feed eight pointwise mixtures, then sixteen signed 3×3 filters. The last stage returns `172,800` numeric bytes per job. The default example computes absolute differences, a blur of the differences, and directional edges, all in one submission. It works without opening a camera.

The [16-job hardware record](evidence/jobs.jsonl) includes seven small convolution tests, three full filter banks, four two-stage tests, a saved three-face chart and a gray control. All **2,419,200 loop-66 bytes** from the fourteen programmable jobs matched integer references, including borders and unused channels. Each job completed with one dedicated `aie` interrupt, a matching dequeue and successful release. See [the experiment, packing and results](devonn.md) and [firmware provenance](../../journal/devonn_aie_file_input_synth.md).

The [red-team follow-up](red_team.md) found weaknesses in the original acceptance checks. Seven more jobs matched [predictions made before submission](evidence/predictions.json), including a one-bit input change, a one-tap weight change and a hidden-channel permutation. Kernel traces place each interrupt inside the matching enqueue call. Simulated completion without hardware returned a matching frame while producing no feature maps.

The vendor detector still runs its fixed schedule. Only the test process's coefficient buffer changes. This is a private, build-specific research interface. General graph loading, arbitrary shapes, a speedup and an energy benefit are all open questions.

## Replay the captures offline

From `research/aie_file_input/`, with Python 3.9+:

```sh
python3 test_devonn.py -v
python3 audit.py
python3 readback.py evidence/network.bin.gz
python3 readback.py evidence/network.bin.gz --plane loop66 --channel 8 --output difference.gray
python3 readback.py evidence/bank.bin.gz --plane pyramid1 --channel 0 --output half.gray
```

The default replay uses only the standard library. It checks the synthetic captures' input and coefficient digests, all nine pyramid planes, the intermediate maps and independent arithmetic references, plus rejection of corrupted and mismatched results. `readback.py` accepts the included gzip captures and local `.bin` dumps. It checks the recorded configuration, completion and payload digest. Use a new output path. A selected channel is one row-major byte per pixel. With no `--channel`, a pyramid level contains three consecutive planes; a feature map has 16 interleaved channels.

`audit.py` replays the seven additional jobs and two setup controls against the frozen predictions and [trace events](evidence/traces.txt). NumPy enables a second arithmetic implementation and comparisons with eight competing models. The full test suite also accepts two external inputs: `AIE_ITS_CHART` points at the original [Android Camera ITS chart](https://android.googlesource.com/platform/cts/+/ba4e27a1b61d09d46e50cc10103a784c80c2ff93/apps/CameraITS/tests/scene2_a/scene2_a.png); `AIE_FDVT_LIB` points at the matched arm64 `libmtkcam_fdvt.so`. The latter lets [Unicorn](verify_tables.py) reproduce the vendor setup, verify the **entire** coefficient buffer and test the vendor completion path with simulated kernel calls. Neither external file ships here.

```sh
python3 -m pip install numpy==2.0.2 Pillow==11.3.0 unicorn==2.1.4 pyelftools==0.32
python3 audit.py --arithmetic
AIE_ITS_CHART=/path/to/scene2_a.png AIE_FDVT_LIB=/path/to/libmtkcam_fdvt.so python3 test_devonn.py -v
```

## Run on the matched phone

**Use only an idle, authorized test device on `U1TO34.1-157-5`.** Close camera clients and keep the handset connected. The launcher requires existing root access through `su`, enforcing SELinux, the exact build and artifact digests, idle FDVT and camera ISP modules, and a battery temperature below 40°C. `DEVONN_CLIENT` runs as root; point it only at your own reviewed build. Each invocation installs a temporary executable, checks it and removes it afterwards. It makes no persistent change to the vendor stack.

Run one command at a time. **Stop on any failure.** A host timeout leaves device completion unknown. If both device waits fail, the client deliberately retains the mappings because there is no verified cancellation contract. Do not resubmit, kill the client, or start another camera user while ownership is uncertain. See [completion and recovery limits](devonn.md#completion-and-recovery-limits).

Build with Android NDK r27d, arm64 API 34. These examples use Bash or zsh, `ANDROID_NDK_HOME` and the repo's ADB wrapper. On Linux change `darwin-x86_64` to `linux-x86_64`. Select a single handset with `ANDROID_SERIAL` if necessary. Activate a Python environment with Pillow before running the image tests.

```sh
work=$(mktemp -d)
export DEVONN_CLIENT="$work/devonn"
cc="$ANDROID_NDK_HOME/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android34-clang"
"$cc" -std=gnu11 -O2 -Wall -Wextra -Werror -fstack-protector-strong devonn.c -ldl -o "$DEVONN_CLIENT"
python3 devonn.py probe
python3 devonn.py setup
```

`probe` resolves symbols; `setup` initializes the detector, checks its allocations, tables and coefficients, then releases it. Neither submits a frame. Optionally set `export DEVONN_DUMP="$work"` to retain each native response on the host. **These dumps contain image data.** Keep the directory private. `--output` on the two filter tools writes only the verified final feature map.

### Factory detector and small convolution suite

```sh
adapter=(--adapter ./devonn_adapter.py --timeout 12
  --target-build motorola/devonn_g_sys/devonn:14/U1TO34.1-157-5/2804ae-5eee1:user/release-keys
  --completion-source devonn-fdvt-wait-dequeue-aie)
python3 file_test.py --blank "${adapter[@]}"
python3 file_test.py --image /path/to/scene2_a.png --expect-at 110,230 --expect-at 320,230 --expect-at 555,230 "${adapter[@]}"
python3 convolution_test.py "${adapter[@]}"
```

The saved PNG/JPEG is oriented, sized to fit `640×480` and centered on gray. The adapter converts the canvas to luma, resizes to `480×360` and supplies neutral chroma in packed YUYV. The chart returned 173 raw candidates, reduced to three distinct boxes by **host** non-maximum suppression; the blank returned none. The small suite compares three kernels on two inputs and repeats the first identity. Without `--adapter`, `file_test.py` and `convolution_test.py` only prepare inputs or references.

### Full-size signed filters and two-stage computation

```sh
python3 bank_test.py --output "$work/bank.hwc"
python3 bank_test.py --weights evidence/heldout.weights
python3 bank_test.py --image /path/to/scene2_a.png
python3 network_test.py --output "$work/network.hwc"
python3 network_test.py --filters evidence/alternative.filters
python3 network_test.py --filters evidence/alternative.filters --mix evidence/alternative.mix
python3 network_test.py
```

Both default to deterministic synthetic inputs. Their output files are **raw device bytes** in `[90,120,16]` order, after comparison with the CPU reference. All indices below start at zero.

The host checks each packed weight patch against the request. It also checks full-buffer digests for all patches in `evidence/jobs.jsonl` and `evidence/predictions.json`. Keep both files with the tools. For weights outside this set, export `AIE_FDVT_LIB` with the matched ELF and install the emulator dependencies for a full-buffer comparison. Without the ELF, the client still checks factory initialization and that the full buffer stayed unchanged during execution.

| Tool | Input | Signed, two's-complement coefficient files |
|---|---|---|
| `bank_test.py` | `--input`: 10,800 row-major bytes, values `0,16,…,112`. `--image`: quantize luma to those levels. | `--weights`: 144 bytes `[16,3,3]`, absolute sum ≤16 per filter. Channels 0–8 copy the nine taps, 9 blurs, 10 uses the asymmetric kernel, 11–14 are opposite Sobel directions, 15 is a Laplacian. |
| `network_test.py` | `--input`: two consecutive `120×90` byte planes A and B, values `0…127`. `--images A.png B.png`: prepare each as a `120×90` canvas and take `luma // 2`. | `--mix`: 16 bytes `[8,2]`. `--filters`: 1,152 bytes `[16,8,3,3]`. Entries in `[-16,16]`; each output's 72 spatial coefficients have absolute sum ≤32. |

For example, the following writes the absolute difference of two saved images to a `120×90` byte plane. The only host operation on the resulting tensor is selecting channel 8.

```sh
python3 network_test.py --images A.png B.png --output "$work/pair.hwc"
python3 -c 'import sys; sys.stdout.buffer.write(sys.stdin.buffer.read()[8::16])' < "$work/pair.hwc" > "$work/difference.gray"
```

The default network's channels 0–7 are A, B, positive A−B, positive B−A, rounded mean, saturated sum, rounded A/16 and rounded 15B/16. Channel 8 is `|A−B|`, 9 blurs it, 10–11 blur the individual directional differences and 12–15 apply opposing Sobel filters to the magnitude. Each stage rounds and clamps separately. [See the equations and example pixel.](devonn.md#two-programmable-stages)

## Adapter contract

Supply `--adapter /path/to/executable`, `--target-build <fingerprint>` and `--completion-source <documented hardware signal>`. The executable handles a single request. It reads a UTF-8 JSON line followed immediately by `byte_count` binary bytes and EOF. The line contains `version` (1), `request_id`, `target_build`, `timeout_ms`, `pixel_format` (`RGB888`), `width`, `height`, `stride_bytes`, `byte_count` and `input_sha256`. Pixels are top-to-bottom, left-to-right, with no row padding. The host does not save a copy of the pixel buffer.

The adapter must verify the target before submitting, use the matched vendor detector and buffer contract, and retain buffer ownership through completion or supported cancellation/drain. Send diagnostics to stderr. On success, return one JSON object on stdout:

```json
{
  "version": 1,
  "request_id": "<copied from request>",
  "target_build": "<verified device fingerprint>",
  "input_sha256": "<digest of the verified input bytes>",
  "backend": "fdvt",
  "status": "ok",
  "job_id": "<submitted device job>",
  "completion": {
    "job_id": "<completed device job>",
    "source": "<documented hardware completion source>",
    "status": "ok",
    "evidence": "<reference to the actual completion record>"
  },
  "result_job_id": "<device job that produced the result>",
  "faces": [{"bounds": [80, 120, 150, 240], "score": 0.94}]
}
```

The IDs must come from the corresponding submission, completion and result association. `bounds` are `[left, top, right, bottom]` with exclusive right/bottom, mapped back to host-image coordinates; the normalized score is in `[0, 1]`. The runner checks the envelope and optional face assertions. `adapter_result_checked` means those checks passed; hardware attribution depends on the actual completion evidence. A timed-out runner cannot confirm that a device job or its buffers were released.

The JSON above describes the generic minimum. **For this Devonn build**, the CLI also requires the `native` object returned by [the supplied adapter](devonn_adapter.py), with matching PID and times, interrupt counts, completion, release, configuration, candidate counts, input and coefficient hashes and per-plane digests. The runner reads the interrupt counter itself before and after invoking the executable. A capture replays offline through `test_devonn.py` or `audit.py`. Use `--adapter` only for live tests with a trusted executable.

### Single-kernel request

```sh
python3 convolution_test.py
```

This prints `reference_only` and seven exact test vectors: identity, blur and asymmetric kernels on a `16×16` impulse and patterned plane, followed by a repeat of the impulse with the identity kernel. Input and expected output are included as hex, so the vectors can be used with an engineering tool independently. The reference uses one-channel 3×3 cross-correlation, unit stride, zero bias, division by 16 and no border padding. The `14×14` output represents the interior of the input. Samples are multiples of 16, so the reference results do not depend on rounding. The logical image dimensions and layout are **host test parameters**; a native adapter may need to embed the plane in a supported layer shape and extract the same region.

The adapter uses the same transport and completion fields as the image test above. The extra request fields are `operation` (`convolution_3x3`), `kernel` (three rows, row-major order), `kernel_sha256` (digest of the nine unsigned logical coefficients in row-major order), and `divisor`. The test input bytes are tightly packed `GRAY8`. Devonn embeds this tile at `(40,30)`, verifies the complete output map including the halo and unused channels, then extracts channel 0 of loop 66 at `(41,31)` through `(54,44)` inclusive.

In place of `faces`, return these fields alongside the standard request, job and completion fields:

```json
{
  "operation": "convolution_3x3",
  "kernel_sha256": "<digest of the logical coefficients applied at submission>",
  "layer_configuration": "<stable identifier of effective device layer settings>",
  "layer_output": {
    "source": "fdvt_layer",
    "width": 14,
    "height": 14,
    "gray8_hex": "<hex for 196 output bytes>",
    "evidence": "<reference to output readback from this hardware job>"
  }
}
```

Use the same layer and effective configuration for every job: geometry, arithmetic and output tap stay fixed while the kernel changes. Derive the configuration identifier from the applied settings, excluding buffer handles and coefficient data. The output comes from the layer before pooling or detection postprocessing. Unpack and crop via the documented layout; keep the hardware computation visible in the readback. Tie each completion and output to a unique device job, retain the underlying records, and release buffers through the supported completion or drain procedure. The host submits one case at a time and stops on the first failure.

`adapter_results_checked` verifies the test vectors and the consistency of the adapter's records. For a hardware pass, review the actual coefficient submission, FDVT completion, and layer readback for those jobs. The identity repeat should recover the first output after the other kernels have run.
