"""Reconstruct both original study paths privately, without local build data."""
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
INVENTORY = "eaeb922efc50ee6aca1cb31333ce91a73548f6057c4ddd3ede03530c28789c1b"
RUNS = {
    "hidden-consequence": (("assay", "results"), ("recount", "recount"), ("wires", "wires")),
    "state-discovery": (("run", "results"), ("recount", "recount"), ("trace", "trace")),
}


def checked(path, digest):
    if path.is_symlink() or not path.is_file() or path.resolve() != path:
        raise ValueError(f"missing or linked file: {path}")
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"changed file: {path}")
    return data


def stage(root, source=ROOT):
    """Check and copy the same bytes. Never execute a partial inventory."""
    here = source / "research/cog-to-cogs"
    manifest = checked(here / "predictive.sha256", INVENTORY)
    studies = {here / name for name in RUNS}
    files = {}
    for line in manifest.decode().splitlines():
        digest, name = line.split("  ")
        path = source / name
        files[path] = checked(path, digest)
    for folder in studies:
        for path in folder.iterdir():
            if path.suffix in (".py", ".json") and path not in files:
                raise ValueError(f"unexpected study file: {path}")
    for path, data in files.items():
        if path.parent in studies:
            dest = root / "build/cog-to-cogs" / path.parent.name / path.name
        else:
            dest = root / path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as f:
            f.write(data)
    return len(files)


def main():
    if sys.argv[1:] not in ([], ["--check"]) or not __debug__:
        sys.exit("usage: python3 -IBS replay_predictive.py [--check]")
    with TemporaryDirectory(prefix="moltar-predictive-") as directory:
        root = Path(directory)
        try:
            count = stage(root)
        except (ValueError, OSError) as error:
            sys.exit(f"predictive inventory: {error}")
        if sys.argv[1:]:
            print(f"PASS {count} predictive files")
            return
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
