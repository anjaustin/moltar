"""Optional one-off Android CPU run. Only the reviewed binary can launch.

Requires a new output directory and explicit device selection. Unprivileged
shell, process-local affinity, one process, timeout, then remove its file.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

from bench import FLAGS, HERE, audit, render, require, sha

ADB = HERE.parents[1] / "tools/android/adb"
BUILD = "motorola/devonn_g_sys/devonn:14/U1TO34.1-157-5/2804ae-5eee1:user/release-keys"
CLIENT = "b41730ccf1e3ef7940a394f3090aa49d004744d6568b9e8bf57484e6fa8cd9a2"
SOURCE = "ad45cac2d02384d4accfcca12d34b6730636a2f0c30bd049fd8da709f8b322fe"
HEADER = "c77e869830e0b1c0ed5b57f9f2095e69c9976dc2c115499da78ad2037cce3292"
PREDICTION = "2ea254cbac489e38186b3d1c98efe954ac7a7db07535652eb2c06cbd72845f1f"
PLANS = (
    (CLIENT, HEADER, PREDICTION),
    ("3ddf1eacbb6c183184c1acd104d00ae5259972908b804b1d4ec2515ad076ff9d",
     "0a2df66e0947b0f169722aa9626256841f852c3ea25b9544e8fcabb42eeaa272",
     "0304890e67c1a9323219d54e3a6c763d3a727e37f7842e1b0697d3b2208f8675"),
)


def capture(serial, binary, folder, backward=False):
    client, header, prediction = PLANS[backward]
    blob = binary.read_bytes()
    require(sha(blob) == client and sha(render(backward)) == header and sha((HERE / "bench.c").read_bytes()) == SOURCE,
            "unreviewed binary, schedule or source")

    def shell(command, data=b"", timeout=8):
        proc = subprocess.run([ADB, "-s", serial, "shell", "-T", command], input=data,
                              capture_output=True, check=True, timeout=timeout)
        require(not proc.stderr, "unexpected device diagnostic")
        return proc.stdout

    def identify():
        lines = shell("""set -e
getprop ro.build.fingerprint
getprop sys.boot_completed
getenforce
id -u
taskset 40 sh -c 'grep Cpus_allowed_list /proc/self/status'
cat /sys/class/power_supply/battery/temp""").decode().splitlines()
        require(lines[:4] == [BUILD, "1", "Enforcing", "2000"] and lines[4].split() == ["Cpus_allowed_list:", "6"]
                and 0 < int(lines[5]) < 400, "unexpected build, affinity or temperature")
        return int(lines[5])

    before = identify()
    folder.mkdir(exist_ok=False)
    temp = shell("mktemp -d /data/local/tmp/ca_work.XXXXXXXX").decode().strip()
    require(re.fullmatch(r"/data/local/tmp/ca_work\.[0-9A-Za-z]{8}", temp), "unknown temporary path")
    path = temp+"/bench"
    try:
        check = shell(f"set -e\ncat > {path}\nchmod 700 {path}\nsha256sum {path}", blob)
        require(check.decode().split() == [client, path], "upload mismatch")
        stdout = shell(f"exec timeout -s KILL 20 taskset 40 {path}", timeout=27)
        (folder / "stdout.txt").write_bytes(stdout)
    finally:
        shell(f"set -e\nrm -f {path}\nrmdir {temp}")
    after = identify()
    require(sha(stdout.partition(b"ns 0 0 ")[0]) == prediction, "native preflight mismatch")
    audit(stdout, backward)
    report = {
        "build": BUILD, "uid": 2000, "cpu": 6, "temp_tenths_c": [before, after],
        "flags": list(FLAGS), "compiler": "NDK r27d aarch64-linux-android34-clang 18.0.4",
        "source": SOURCE, "header": header, "client": client, "capture": sha(stdout),
        "untimed_prefix": prediction, "timeout_seconds": 20,
    }
    (folder / "run.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--backward", action="store_true")
    args = parser.parse_args()
    capture(args.serial, args.binary, args.folder, args.backward)
