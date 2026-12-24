"""Reconstruct both original study paths privately, without local build data."""
from hashlib import sha256
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS = {
    "hidden-consequence": (("assay", "results"), ("recount", "recount"), ("wires", "wires")),
    "state-discovery": (("run", "results"), ("recount", "recount"), ("trace", "trace")),
}
SHARED = ("research/cog-to-cogs/generation/pulse.py",
          "research/cog-to-cogs/retention/behaviors.py",
          "research/cog-to-cogs/retention/results.json",
          "research/cog-to-cogs/retention/switches.py",
          "archive/research/ca_routing/fabric.py",
          "archive/research/ca_routing/learn.py")


def stage(root):
    for name in SHARED:
        (root/name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, root/name)
    for study in RUNS:
        dest = root/"build/cog-to-cogs"/study
        dest.mkdir(parents=True)
        for f in (HERE/study).iterdir():
            if f.suffix in (".md", ".py", ".json"):
                shutil.copyfile(f, dest/f.name)


def main():
    if len(sys.argv) != 1 or not __debug__:
        sys.exit("usage: python3 -IBS replay_predictive.py")
    with TemporaryDirectory(prefix="moltar-predictive-") as directory:
        root = Path(directory)
        stage(root)
        for study, runs in RUNS.items():
            folder = root/"build/cog-to-cogs"/study
            for script, result in runs:
                data = subprocess.check_output([sys.executable, "-IBS", folder/(script+".py")],
                                               cwd=root)
                if data != (folder/(result+".json")).read_bytes():
                    sys.exit(f"output mismatch: {study}/{script}")
                print("PASS", study, script, sha256(data).hexdigest(), flush=True)


if __name__ == "__main__":
    main()
