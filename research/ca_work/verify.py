"""Offline replay. Pinned observations fail closed on a mismatch."""

import hashlib
import subprocess
import sys
from pathlib import Path

import bench
import read_times

HERE = Path(__file__).resolve().parent
PARENTS = {
    "ca_applications/activity.py": "439dafd6e2e9820b9a32beb4b0f541e1c891b0dbc54c72fb11b9ab7bc0e33bc6",
    "ca_applications/events.py": "acd03246e887d0036300cda26ed6368604beb4a197ee1d066532946a0ec413ef",
    "ca_applications/fixture.py": "ba5b42c8b301f452672231a82eff89ca6626403154f7f3e8dcdf47c334f46118",
    "ca_routing/identify.py": "b631861a98bf1476b187e5d8c8dc15e6f5dd75816915b2372b05deb0ea1e3e29",
    "ca_routing/fabric.py": "de005562fbe6e40272aa65bd3d46c7e06673c3faeb31cc5bbfecdc898d116887",
    "ca_routing/learn.py": "b9b422c3e7db37986e451dd72556a337371e6594790cee2cb24bcf747375122d",
    "ca_routing/paired_audit.py": "7d71c73e95100e805b173f8fbae62b3bd1b41a12da87c4e16afecc883f50061d",
    "ca_routing/physical_audit.py": "eb56a00c67ff0b44c92d505856fa4399f410875853d32c87bfefe62a9877aa58",
}
RESULTS = {
    "evidence.py": "09266160ffc4915c9a53f90d8ad515c533a70deba9031a03b02207bb2b32555a",
    "costs.py": "a5d73e21f1db4df37abc393d1cad8dbb206201f65bb94597b7296163a2d4da82",
    "recovery.py": "b069686b4071cc374883a97c495622b53bb2f3cd54937df78ab4993d55d7217c",
}


def check(name, data, expected):
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise ValueError(f"{name}: expected {expected}, received {actual}")


def verify():
    for name, digest in PARENTS.items():
        check(name, (HERE.parent / name).read_bytes(), digest)
    print(len(PARENTS), "prior sources unchanged", flush=True)
    for name, digest in RESULTS.items():
        output = subprocess.check_output([sys.executable, "-B", "-S", HERE / name])
        check(name, output, digest)
        print(name, "reproduced:", digest, flush=True)
    for backward, folder in enumerate(("moto", "crossover")):
        independent = read_times.read(folder)
        predicted = bench.replay(backward)
        for (m, k, r), values in predicted.items():
            key = bench.POLICIES[k], bench.METHODS[m]
            if values != [pair[r] for pair in independent[key]]:
                raise ValueError(f"{folder}: timing readers disagree on {key}")
        print(folder, "all 576 panels and preflight verified", flush=True)


if __name__ == "__main__":
    verify()
