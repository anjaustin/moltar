# Hardware Compatibility

## Validated Hardware

### Motorola Moto G Power 5G (2023) — Primary Target

| Spec | Value |
|------|-------|
| **Codename** | `devonn` |
| **SKU** | XT2311-4 |
| **SoC** | MediaTek MT6855V / Dimensity 930 |
| **CPU (big)** | 2x Cortex-A78 @ 2.2 GHz |
| **CPU (little)** | 6x Cortex-A55 @ 2.0 GHz |
| **ISA** | ARMv8.2-a |
| **NEON extensions** | DOTPROD (`asimddp`), FP16 (`fphp`, `asimdhp`) |
| **Missing extensions** | I8MM, SVE, SVE2 |
| **RAM** | `MemTotal: 3683980 kB` (3.51 GiB visible to Android) |
| **DRAM bandwidth** | Historical streaming measurement: 15.5 GB/s (2 threads, Android stopped) |
| **L1D cache** | 64 KB per core |
| **L2 cache** | 256 KB per A78 core |
| **L3 cache (DSU)** | ~1 MB shared |
| **Cache line** | 64 bytes |
| **GPU** | PowerVR BXM-8-256 |
| **GPU compute** | OpenCL 3.0, 128-wide SIMD, 28 KB local mem, 950 MHz max |
| **Data partition** | 111.1 GiB reported by `df -k /data` |
| **Android** | 14, kernel 5.10.205 |
| **Root** | Magisk (boot image patched) |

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

The current baseline benchmark used the device's existing governor configuration.

### Memory Hierarchy

```
LCVDB at N=256:   16 KiB topology + 16 KiB vectors = 32 KiB
LCVDB at N=512:   32 KiB topology + 32 KiB vectors = 64 KiB
LCVDB at N=4096: 256 KiB topology + 256 KiB vectors = 512 KiB
```

### DRAM Bandwidth (Measured)

| Configuration | Bandwidth |
|--------------|-----------|
| 1 thread, Android running | ~8 GB/s |
| 2 threads, Android running | ~11 GB/s |
| 1 thread, Android stopped | ~10 GB/s |
| **2 threads, Android stopped** | **15.5 GB/s** |
| Theoretical max (LPDDR4X 4266 dual) | ~17 GB/s |

This historical streaming benchmark indicates bandwidth contention from Android services. The current workflow keeps Android running.

### GPU Details (PowerVR BXM-8-256)

Confirmed via OpenCL probe:

| Spec | Value |
|------|-------|
| Vendor | Imagination Technologies |
| Device | PowerVR BXM-8-256 |
| OpenCL version | 3.0 |
| Max compute units | 2 |
| Max work group size | 512 |
| SIMD width | 128 |
| Local memory | 28 KB |
| Global memory | ~5.5 GB (shared with CPU) |
| Max clock | 950 MHz |

GPU is useful for async VDB search during LLM inference, but dispatch overhead (~40 us) makes it slower than CPU for standalone queries.

## Device Setup

### Root Access

Device is rooted via Magisk (boot image patch method). Required for:
- Stopping Android framework (`su -c 'stop'`)
- Setting CPU governors (`su -c 'echo performance > ...'`)
- Magisk service scripts (auto-setup on boot)

### Boot Script

`/data/adb/service.d/moltar_perf.sh`:
```bash
#!/system/bin/sh
# Stop Android framework to free DRAM bandwidth
stop
# Lock big cores to max frequency
echo performance > /sys/devices/system/cpu/cpu6/cpufreq/scaling_governor
echo performance > /sys/devices/system/cpu/cpu7/cpufreq/scaling_governor
```

### Models on Device

Located at `/data/local/tmp/`:

| File | Size |
|------|------|
| LFM2-350M-Q4_0-pure.gguf | 190 MiB |
| LFM2-350M-Q8_0.gguf | 359 MiB |
| LFM2-700M-Q4_0.gguf | 446 MiB |
| LFM2-1.2B-Q4_0.gguf | 696 MiB |
| LFM2.5-1.2B-Thinking-Q4_0.gguf | 696 MiB |

## Toolchain

| Tool | Path / Version |
|------|---------------|
| NDK | `/opt/android-ndk-r27c` |
| NDK clang | `aarch64-linux-android33-clang` |
| Cross-GCC | `aarch64-linux-gnu-gcc` (system) |
| ADB | system install |
