"""Only the boxed checkpoint and the two original Parquet files enter the audit."""
from hashlib import file_digest, sha256
from pathlib import Path
import json
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
BASE = ROOT/"build/cog-to-cogs/wikitext2"
ZIP = BASE/"wikitext2-checkpoint.zip"
ARCHIVE = "8850bf1fba7230e7bd5a6bf58da900b49e46dff7eaa9844a02bce9cca1edf919"
HASH = {
    "train":"e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation":"204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def data(split):
    expected = HASH[split]
    path = BASE/"dataset"/(split+"-00000-of-00001.parquet")
    assert digest(path) == expected
    return path


def verify():
    if not __debug__ or not sys.flags.isolated or not sys.dont_write_bytecode:
        sys.exit("Run python -IB with assertions")
    assert digest(ZIP) == ARCHIVE
    with zipfile.ZipFile(ZIP) as z:
        assert len(z.namelist()) == len(set(z.namelist())) == 20
        for name in z.namelist():
            with z.open(name) as f:
                assert file_digest(f, "sha256").hexdigest() == digest(ROOT/name)
    for split in HASH:
        data(split)


def lock(names):
    import pyarrow
    verify()
    return dict(archive=ARCHIVE, data=HASH, python=digest(Path(sys.executable)),
                pyarrow=pyarrow.__version__,
                sources={n:digest(HERE/n) for n in ("PLAN.md", "pins.py", *names)})


def line(item):
    return (json.dumps(item, separators=(",", ":"), sort_keys=True)+"\n").encode()


def save(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, sort_keys=True, indent=2), file=f)


def start(out, names):
    frozen = lock(names)
    out.mkdir(parents=True, exist_ok=False)
    save(out/"lock.json", frozen)
    print("locked", digest(out/"lock.json"), flush=True)
    return frozen
