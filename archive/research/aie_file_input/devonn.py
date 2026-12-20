"""Run the pinned arm64 FDVT client on an idle, rooted Devonn via ADB."""

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
ADB = HERE.parents[1] / "tools/android/adb"
BUILD = "motorola/devonn_g_sys/devonn:14/U1TO34.1-157-5/2804ae-5eee1:user/release-keys"
PINNED = {
    "/vendor/lib64/mt6855/libmtkcam_fdvt.so": "bb899fbd024e18e0e62ca9efe0cf0ef9db16cf05cee2fca57ca4800431f4743e",
    "/vendor/lib64/mt6855/libmtkcam_imem.so": "ddd671b18a1c32b0d771926addde5f5cae08f76fd58fcff896b3fa9bb0e570c0",
    "/vendor/lib64/mt6855/libfeature.face.so": "7e43d80e70c1062cb6d0e42ad5d0f58fa3aa53041343adbfe9efd8ddb02b4d62",
    "/vendor_dlkm/lib/modules/camera_fdvt_isp51.ko": "39cbd453dc71c0f1fc58e4133626ac7e15c7d38f88e49322f83226d0bda55c75",
    "/sys/module/camera_fdvt_isp51/notes/.note.gnu.build-id": "e6bf232caec9fd89d1387dbcaedc0ae9c8837d5937ce17edde746821f46e9168",
}
TEST_DIR = "/data/local/tests/vendor"
SOURCE = "devonn-fdvt-wait-dequeue-aie"
CONFIG = "3a870e3aa4883c2076634563e8a3daee436d26033e9cd2308f5999555a26bed3"
FACTORY = "ede8cfbb594ba349ad7ed4f500ce2c217f28fb76249c5a7814df04e2c84b119e"
LEDGER = "4d500e15a1deec975eebfc294104efc813cbf10f03b5a8713f2df1183d53aa80"
PREDICTIONS = "a404baad3d282cae635a61fb922096548f9dc6ff7959f18796def542e584246d"
W, H = 480, 360
LAYOUT = {
    "pyramid0": (W, H, 3, "CHW"), "pyramid1": (240, 180, 3, "CHW"), "pyramid2": (120, 90, 3, "CHW"),
    "loop64": (240, 180, 16, "HWC"), "loop65": (120, 90, 16, "HWC"), "loop66": (120, 90, 16, "HWC"),
}
SLICES = {name: w*h*c for name, (w, h, c, _) in LAYOUT.items()}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def evidence(name, expected):
    data = (HERE / "evidence" / name).read_bytes()
    if digest(data) != expected:
        raise ValueError(f"changed evidence: {name}")
    return data


@lru_cache(maxsize=1)
def recorded_kernels():
    """Full-buffer checks for the archived patches, without shipping vendor weights."""
    known = {"": FACTORY}
    jobs = [json.loads(row)["native"] for row in evidence("jobs.jsonl", LEDGER).splitlines()]
    jobs.extend(json.loads(evidence("predictions.json", PREDICTIONS))["cases"].values())
    for job in jobs:
        patch, full = job["packed_sha256"], job["native_kernel_sha256"]
        if known.setdefault(patch, full) != full:
            raise ValueError("inconsistent recorded kernel")
    return known


def root(command, payload=b"", timeout=8):
    return subprocess.run(
        [ADB, "shell", "-T", "su -c " + shlex.quote(command)],
        input=payload, stdout=subprocess.PIPE, timeout=timeout, check=True,
    ).stdout


def verify_target():
    build = subprocess.check_output(
        [ADB, "shell", "-T", "getprop ro.build.fingerprint"], timeout=5, text=True
    ).strip()
    if build != BUILD:
        raise ValueError("unsupported build")
    checks = root("""
set -e
test "$(id -u)" = 0
test "$(getenforce)" = Enforcing
test "$(getprop sys.boot_completed)" = 1
test "$(getprop ro.product.device)" = devonn
test "$(cat /sys/module/camera_fdvt_isp51/refcnt)" = 0
test "$(cat /sys/module/camera_isp/refcnt)" = 0
test "$(cat /sys/class/power_supply/battery/temp)" -lt 400
sha256sum """ + " ".join(PINNED)).decode()
    if {path: digest for digest, path in map(str.split, checks.splitlines())} != PINNED:
        raise ValueError("vendor or kernel module identity mismatch")


def irq_count():
    fields = root("grep -E '[[:space:]]aie$' /proc/interrupts").split()
    if (len(fields) != 13 or fields[0] != b"120:" or fields[9:] != [b"GICv3", b"213", b"Level", b"aie"]
            or not all(x.isdigit() for x in fields[1:9])):
        raise ValueError("unexpected AIE interrupt line")
    return sum(map(int, fields[1:9]))


def check_launch(action, output, before, after, elapsed_ns):
    """Bind native counters to fresh readings outside the client process."""
    if action in ("probe", "setup"):
        if before != after:
            raise ValueError("unexpected AIE interrupt during setup")
        return
    check_observation(json.loads(output.partition(b"\n")[0]), before, after, elapsed_ns)


def check_observation(job, before, after, elapsed_ns):
    check_native(job)
    if (job["irq_before"], job["irq_after"]) != (before, after):
        raise ValueError("AIE counters differ from the launcher's observations")
    if job["done_ns"] - job["submitted_ns"] > elapsed_ns:
        raise ValueError("native interval exceeds whole client invocation")


def run(binary, action, payload=b"", timeout=8):
    if action not in ("probe", "setup"):
        recorded_kernels()  # Check local records before touching the handset.
    deadline = time.monotonic() + timeout
    verify_target()
    blob = binary.read_bytes()
    directory = root(f"mktemp -d {TEST_DIR}/moltar.XXXXXXXX").decode().strip()
    if not re.fullmatch(rf"{TEST_DIR}/moltar\.[a-zA-Z0-9]{{8}}", directory):
        raise ValueError("unexpected temporary directory")
    program = directory + "/client"
    try:
        sha = root(f"set -e\ncat > {program}\nchmod 700 {program}\nsha256sum {program}", blob)
        if sha.decode().split() != [digest(blob), program]:
            raise ValueError("device client checksum mismatch")
        before = irq_count()
        remaining = deadline - time.monotonic()
        if remaining < 5:
            raise ValueError("insufficient time for wait and drain; no job started")
        start = time.monotonic_ns()
        output = root(f"exec {program} {shlex.quote(action)}", payload, remaining)
        elapsed = time.monotonic_ns() - start
        if root("cat /sys/module/camera_fdvt_isp51/refcnt").strip() != b"0":
            raise ValueError("FDVT still in use")
        check_launch(action, output, before, irq_count(), elapsed)
        return output
    finally:
        root(f"rm -f {program}\nrmdir {directory}")


def is_digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def check_native(job):
    if not isinstance(job, dict) or job.get("target_build") != BUILD or job.get("configuration") != CONFIG:
        raise ValueError("wrong build or effective configuration")
    if not isinstance(job.get("request_id"), str) or not re.fullmatch("[0-9a-f]{32}", job["request_id"]):
        raise ValueError("invalid request identifier")
    ints = ("pid", "submitted_ns", "done_ns", "irq_before", "irq_after", "wait", "dequeued", "total")
    if (any(type(job.get(key)) is not int for key in ints)
            or job["pid"] <= 0 or job["submitted_ns"] <= 0 or not 0 <= job["total"] <= 3072
            # Conservative sanity floor for this fixed ~12 ms schedule, not a hardware guarantee.
            or job["done_ns"] - job["submitted_ns"] < 1_000_000
            or job["wait"] != 1 or job["dequeued"] != 1
            or job["irq_before"] < 0 or job["irq_after"] != job["irq_before"] + 1
            or job.get("buffers_matched") is not True or job.get("released") is not True):
        raise ValueError("FDVT completion, interrupt or release mismatch")
    full, patch = job.get("native_kernel_sha256"), job.get("packed_sha256")
    if (not all(is_digest(job.get(k)) for k in ("yuyv_sha256", "readback_sha256", "native_kernel_sha256"))
            or (patch != "" and not is_digest(patch))
            or (patch == "") != (full == FACTORY) or full == "0"*64
            or recorded_kernels().get(patch, full) != full):
        raise ValueError("invalid digest or unexpected full coefficient buffer")


def unpack(output):
    """Check metadata, known kernel digests and payload integrity without an input."""
    line, separator, raw = output.partition(b"\n")
    if not separator or len(raw) != sum(SLICES.values()):
        raise ValueError("wrong native readback length")
    job = json.loads(line)
    check_native(job)
    levels = job.get("levels")
    if (not isinstance(levels, list) or len(levels) != 3
            or any(not isinstance(level, list) or len(level) > 1024 for level in levels)
            or any(not isinstance(row, list) or len(row) != 5 or any(type(v) is not int for v in row)
                   for level in levels for row in level)
            or sum(map(len, levels)) != job["total"]):
        raise ValueError("invalid native candidates or count")
    if job.get("readback_sha256") != digest(raw):
        raise ValueError("corrupt native output")
    planes = {}
    pos = 0
    for name, size in SLICES.items():
        planes[name] = raw[pos:pos+size]
        pos += size
    job["plane_sha256"] = {name: digest(data) for name, data in planes.items()}
    return job, planes


def check_input(job, request_id, yuyv, packed):
    if job.get("request_id") != request_id or job.get("yuyv_sha256") != digest(yuyv):
        raise ValueError("unexpected request identifier or hardware input")
    if job["packed_sha256"] != ("" if packed is None else digest(packed)):
        raise ValueError("unexpected packed coefficients")
    # A novel patch has no archived full-buffer hash. Reconstruct it when the
    # exact vendor ELF is available, otherwise only the patch can be predicted.
    if job["packed_sha256"] not in recorded_kernels() and os.getenv("AIE_FDVT_LIB"):
        from verify_tables import emulate
        factory = emulate(Path(os.environ["AIE_FDVT_LIB"]))
        if digest(factory[:326400] + packed + factory[331552:]) != job["native_kernel_sha256"]:
            raise ValueError("full coefficient buffer differs from emulation")


def pyramid(yuyv):
    # For this unrotated 1:1 YUYV path, neutral chroma yields three identical
    # byte planes. Each successive level takes every other row and column.
    for level, step in enumerate((1, 2, 4)):
        expected = b"".join(yuyv[2*W*y:2*W*(y+1):2*step] for y in range(0, H, step))
        yield f"pyramid{level}", expected * 3


def decode(output, request_id, yuyv, packed=None):
    job, planes = unpack(output)
    check_input(job, request_id, yuyv, packed)
    for name, expected in pyramid(yuyv):
        if planes[name] != expected:
            raise ValueError(f"{name} differs from the source")
    return job, planes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["probe", "setup"])
    parser.add_argument("--binary", type=Path, default=os.environ.get("DEVONN_CLIENT"))
    args = parser.parse_args()
    if not args.binary:
        parser.error("set DEVONN_CLIENT or provide --binary")
    print(json.dumps(json.loads(run(args.binary, args.action)), indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Devonn check failed: {exc}")
