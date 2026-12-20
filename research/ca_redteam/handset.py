"""Optional one-shot CPU measurement on the reviewed build. No root or drivers."""

import argparse
import json
import re
import subprocess
from pathlib import Path

import pairs
import trial
from attack import source_check
from moto import ADB, BUILD
from trial import FLAGS, require, sha

CLIENT = "2dde5972796484a5e449d63080c00da391dfff4f624c7b783016d141db1d1685"
SOURCES = {
    "trial.c": "a0930e2e2f22195e943d5a02ae376dcf95a4260548994c5a15e565d7d5d404a0",
    "schedule.h": "c77e869830e0b1c0ed5b57f9f2095e69c9976dc2c115499da78ad2037cce3292",
    "fixed.h": "4620231e92e5d1e6e8aa262de2fbe20a575e80373e3360be2b0edcc6b3a48644",
    "bench.c": "ad45cac2d02384d4accfcca12d34b6730636a2f0c30bd049fd8da709f8b322fe",
}
PREDICTED = "90870478716aabf0f092d77b32a9d9718d207b2fbc5631c3026cf9dc87633385"
METADATA = "6f374be854cd97b391cc380026b6727a7be56187fa5e246a959914a3216d3ba8"
SECOND = {
    "client": "c20b81bd951dccdaa6a6b56e2f6031dc1ecfa862083c72c8597ffb7910d55b30",
    "sources": {
        "pairs.c": "2b63afcd1353aef477caadeb78c9dc9002082cbf131373c82c1492e136d44f37",
        "schedule.h": SOURCES["schedule.h"],
        "bench.c": SOURCES["bench.c"],
    },
    "prefix": "9f94e5aa0bde107f04f855c8c1f5fb40823e7f2248ca805f31ee27b623c8f6de",
    "metadata": "4e68c7a6b1fa95954ab618c00168f768037981d660cabd18aee08f9d2487fc9c",
}


def capture(serial, binary, folder, isolation=False):
    source_check()
    checker = pairs if isolation else trial
    client = SECOND["client"] if isolation else CLIENT
    sources = SECOND["sources"] if isolation else SOURCES
    predicted = SECOND["prefix"] if isolation else PREDICTED
    blob = binary.read_bytes()
    require(sha(blob) == client and checker.sources() == sources and sha(checker.prefix()) == predicted,
            "unreviewed inputs")

    def shell(command, data=b"", timeout=8):
        proc = subprocess.run([ADB, "-s", serial, "shell", "-T", command], input=data, timeout=timeout,
                              capture_output=True, check=True)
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
    temp = shell("mktemp -d /data/local/tmp/ca_audit.XXXXXXXX").decode().strip()
    require(re.fullmatch(r"/data/local/tmp/ca_audit\.[0-9A-Za-z]{8}", temp), "invalid temporary directory")
    path = temp+"/trial"
    try:
        result = shell(f"set -e\ncat > {path}\nchmod 700 {path}\nsha256sum {path}", blob)
        require(result.decode().split() == [client, path], "upload mismatch")
        raw = shell(f"exec timeout -s KILL 20 taskset 40 {path}", timeout=27)
        (folder / "stdout.txt").write_bytes(raw)
    finally:
        shell(f"set -e\nrm -f {path}\nrmdir {temp}")
    after = identify()
    checker.audit(raw)
    report = {"build": BUILD, "uid": 2000, "cpu": 6, "selinux": "Enforcing", "temp_tenths_c": [before, after],
              "timeout_seconds": 20, "flags": FLAGS, "compiler": "NDK r27d aarch64-linux-android34-clang 18.0.4",
              "client": client, "capture": sha(raw), "sources": sources, "prefix": predicted}
    meta = (json.dumps(report, sort_keys=True, indent=2)+"\n").encode()
    (folder / "run.json").write_bytes(meta)
    print(report, "metadata", sha(meta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--isolation", action="store_true")
    args = parser.parse_args()
    capture(args.serial, args.binary, args.folder, args.isolation)
