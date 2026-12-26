# Moltar research archive

This directory preserves the experiments, device records and prototypes that preceded the [native Moltar workflow](../README.md). Cellular computing continues in [Spacio Ghosto](https://github.com/anjaustin/spacio-ghosto).

## Cellular computing and MediaTek AIE

The 167 files in `research/aie_file_input/` and the four `research/ca_*/` directories match the [original Moltar snapshot at `f7f59d8`](https://github.com/anjaustin/moltar/tree/f7f59d8b992f50d7b5ccd609ea6f53b17abb00db) byte for byte. The [reports](reports/), [journals](journal/) and [research notes](research_notes/) retain their relative paths because the offline checks use them.

| Start here | Evidence |
|------------|----------|
| [MediaTek AIE on Moto G Power](reports/MediaTek%20AIE%20on%20Moto%20G%20Power.md) | [Two programmable convolution stages](research/aie_file_input/README.md) and [seven follow-up jobs](research/aie_file_input/red_team.md) |
| [Computing with cellular routing](reports/Computing%20with%20cellular%20routing.md) | [Routing and Lean proofs](research/ca_routing/README.md), [Moto experiments](journal/ca_physical_synth.md) and [offline replay](journal/ca_physical_turbo.md) |
| [Cellular applications](research/ca_applications/README.md) | Voting, calibration, imaging and timing experiments |
| [Learning and computational activity](reports/Learning%20and%20computational%20activity.md) | [CPU captures](research/ca_work/README.md#captures), [adversarial tests](research/ca_redteam/README.md) and [corrections](journal/ca_redteam_synth.md) |

### Offline replay

For the archived research instructions, “repository root” means **this directory**. From the Moltar root:

```sh
cd archive
python3 -B -S -m unittest discover -s research/ca_routing
python3 -B -S research/ca_work/verify.py
python3 -B -S research/ca_redteam/verify_redteam.py
```

These checks use standard-library Python and saved captures. Keep build outputs outside the study directories: the verification scripts check both file contents and the set of files present. The individual guides cover additional tests and Lean 4.23.0 proofs.

### Project history

[Moltar commit `7fb7963`](https://github.com/anjaustin/moltar/commit/7fb796384c6ad7de5fd8ed6f21acd309a2ef0fcf) introduced the routing and hardware experiments. The MediaTek AIE ran a prepared learning example and query in five frames at two logical ticks per frame. The host copied measured bits between frames. The PowerVR GPU ran feedback and parity learning in separate dispatches. Commit `f7f59d8` added applications, activity measurements and corrections.

On 20 December 2026, the architecture moved to Spacio Ghosto. Its [native C runtime](https://github.com/anjaustin/spacio-ghosto/blob/main/RUNTIME.md) includes ARM64 NEON, a scalar reference, OpenCL and a MediaTek AIE model and transport. See the [CLI and C examples](https://github.com/anjaustin/spacio-ghosto/blob/main/USAGE.md) and [verification record](https://github.com/anjaustin/spacio-ghosto/blob/main/journal/native_turbo.md). Run `make check` in the Spacio Ghosto checkout.

Follow-up experiments: [What does one site actually do?](journal/ca_changes_synth.md) · [Can memory change a decision without changing the evidence?](journal/ca_prior_synth.md) · [A corrected result stays frozen](journal/ca_frozen_synth.md) · [When can a frozen answer change?](journal/ca_proofs_synth.md)

## Earlier projects and device tooling

- [Brack](research/brack/), [SpaceGhost](research/spaceghost/) and [Neural Interposer](docs/NEURAL_INTERPOSER.md): Android, ExecuTorch and Vulkan prototypes. SpaceGhost was an earlier, separate project from Spacio Ghosto.
- [TriX](research/trix_lfm2_chip/), [fabric experiments](research/trix_fabric/), [integer matrix multiplication](research/int_matmul/), [GPU experiments](research/gles_gemv/) and [superseded LCVDB kernels](research/lcvdb/): standalone implementations and benchmarks.
- [Hardware research](MOLTAR.md), [device scripts](scripts/README.md), [setup logs](logs/) and [documentation index](docs/INDEX.md): earlier deployment procedures and observations.

Historical scripts may assume the original checkout layout, change device settings or require build products from earlier experiments. For that layout, see Moltar commit `6854ef6`. The active llama.cpp submodule and Android wrappers remain at the Moltar root. Firmware images, checkpoints and the optional Qdrant binary are local artifacts and are not tracked in this repository; earlier history that tracked them was rewritten on 2026-12-26 (see [HISTORY_REWRITE.md](../HISTORY_REWRITE.md)).
