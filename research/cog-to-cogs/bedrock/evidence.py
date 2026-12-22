"""Publish compact ledgers or package and check the local evidence using stdlib."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
RUN = BASE / "build/cog-to-cogs/bedrock"
PREFIX = "moltar-bedrock/"
PUBLISHED = {
    "routes.json": "results.json",
    "binding.jsonl": "binding/binding.jsonl",
    "binding.json": "binding/results.json",
    "residual.json": "residual/results.json",
    "questions.jsonl": "questions/questions.jsonl",
    "questions.json": "questions/results.json",
    "late.json": "late/results.json",
}


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            h.update(piece)
    return h.hexdigest()


def publish():
    dest = HERE / "observed"
    dest.mkdir()
    for name, src in PUBLISHED.items():
        shutil.copyfile(RUN / src, dest / name)


def files():
    for name, src in PUBLISHED.items():
        assert digest(HERE / "observed" / name) == digest(RUN / src)
    entries = []
    for directory in (RUN, HERE):
        for file in directory.rglob("*"):
            assert not file.is_symlink()
            if file.is_file() and "__pycache__" not in file.parts and file.name != ".DS_Store":
                assert file.suffix in (".json", ".jsonl", ".f32", ".txt", ".lock", ".py", ".mk", ".md", ".c") \
                    or file.name in ("Makefile", ".gitignore"), file
                entries.append(file)
    return {str(file.relative_to(BASE)): digest(file) for file in sorted(entries)}


def archive(path):
    # Fixed metadata; the archive contains neither build products nor model files.
    entries = files()
    inventory = (json.dumps(entries, indent=2, sort_keys=True) + "\n").encode()
    with zipfile.ZipFile(path, "x") as z:
        for name in ["inventory.json"] + sorted(entries):
            info = zipfile.ZipInfo(PREFIX + name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            if name == "inventory.json":
                z.writestr(info, inventory)
                continue
            with (BASE / name).open("rb") as f, z.open(info, "w") as g:
                shutil.copyfileobj(f, g, 1 << 20)
    with path.with_suffix(".zip.sha256").open("x") as f:
        f.write(digest(path) + "  " + path.name + "\n")
    print(len(entries) + 1, "entries;", path.stat().st_size, "bytes;", digest(path))


def verify(path=None):
    entries = files()
    if path is None:
        assert entries == json.loads((BASE / "inventory.json").read_bytes())
    else:
        assert path.with_suffix(".zip.sha256").read_text() == digest(path) + "  " + path.name + "\n"
        with zipfile.ZipFile(path) as z:
            assert z.namelist() == [PREFIX + n for n in ["inventory.json"] + sorted(entries)]
            assert json.loads(z.read(PREFIX + "inventory.json")) == entries
            for name, expected in entries.items():
                with z.open(PREFIX + name) as f:
                    h = sha256()
                    for part in iter(lambda: f.read(1 << 20), b""):
                        h.update(part)
                    assert h.hexdigest() == expected, name
    for script, suffix in (("pathstudy", ""), ("binding", "binding"), ("residual", "residual"),
                           ("questions", "questions"), ("late", "late")):
        subprocess.run([sys.executable, "-B", HERE / (script + ".py"), "replay", RUN / suffix], check=True)
    subprocess.run([sys.executable, "-IB", HERE / "recount.py", RUN], check=True)
    subprocess.run([sys.executable, "-IB", "-m", "unittest", "discover", "-s", HERE], check=True)
    print("PASS:", len(entries), "file hashes and all replay checks")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("publish", "archive", "verify"))
    parser.add_argument("zip", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "publish":
        publish()
    elif args.mode == "archive":
        archive(args.zip)
    else:
        verify(args.zip)
