# Hardware Compatibility

## Validated Hardware

### Motorola Moto G Power 5G (2023) — Primary Target

| Spec | Value |
|------|-------|
| **Codename** | `devonn` |
| **SKU** | XT2311-4 |
| **SoC** | MediaTek `MT6855V/AZA` / Dimensity 930 |
| **CPU (big)** | 2x Cortex-A78 @ 2.2 GHz |
| **CPU (little)** | 6x Cortex-A55 @ 2.0 GHz |
| **ISA** | ARMv8.2-a |
| **NEON extensions** | DOTPROD (`asimddp`), FP16 (`fphp`, `asimdhp`) |
| **Missing extensions** | I8MM, SVE, SVE2 |
| **RAM** | `MemTotal: 3683980 kB` (3.51 GiB visible to Android) |
| **Data partition** | 116,545,504 1K blocks reported by `df -k /data` |
| **Android** | 14, kernel 5.10.205 |
| **Test account** | ADB shell, UID 2000; Android running |

### CPU Features (`/proc/cpuinfo`)

```
Features: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp
          cpuid asimdrdm lrcpc dcpop asimddp
```

Key flags for our kernels:
- `asimddp` (DOTPROD) — used by SDOT GEMV kernels
- `fphp` / `asimdhp` — FP16 support
- `asimd` — NEON baseline

The tested kernel does not advertise I8MM or SVE. The Android build targets DOTPROD and FP16.

### CPU Topology

```
Core 0-5: Cortex-A55 (little)
Core 6-7: Cortex-A78 (big)     — selected by the benchmark affinity mask (taskset c0)
```

The benchmark left the existing CPU governors unchanged. CPU 6 reported `sugov_ext`.

### Memory Hierarchy

```
LCVDB at N=256:   16 KiB topology + 16 KiB vectors = 32 KiB
LCVDB at N=512:   32 KiB topology + 32 KiB vectors = 64 KiB
LCVDB at N=4096: 256 KiB topology + 256 KiB vectors = 512 KiB
```

These are array sizes. The test did not measure cache residency. Earlier
streaming and PowerVR OpenCL experiments are historical. The current
Android deployment uses the CPU for both inference and retrieval.

## Device Setup

Use the [Android quick start](README.md#android) and [verified models](README.md#checkpoints).
The foreground launcher leaves governors, Android services and any other
server processes alone. The shell must be able to read its libraries and
checkpoints and write its own session and index. Boot integration and
privileged setup are outside the measured workflow.

## Toolchain

| Tool | Path / Version |
|------|---------------|
| NDK | r27c via `ANDROID_NDK` (default `/opt/android-ndk-r27c`) |
| NDK clang | `aarch64-linux-android33-clang` |
| Host CMake | 3.31.6 |
| ADB | `tools/android/adb` delegates to Android Platform-Tools |
