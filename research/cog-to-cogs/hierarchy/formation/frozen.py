"""Extract the recorded cues and original outcomes without changing the timing study."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from struct import Struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from evidence import Training, digest, load, save, sources
from timing import BANDS, NAMES, observations

PARENT = "1c695762b4c0079dde330aa970f7855941f8adef0c24ed4c07b0b4cb8969a812"
ITEM = Struct("<I8BIBI")  # row (one-based), eight widths, literal ID, band, known vocabulary
HEAD = Struct("<5I")


class Keys:
    """Tap just the four keys in each original pre-observation snapshot."""
    def __init__(self):
        self.h = sha256()
        self.row = {}

    def update(self, record):
        self.h.update(record)
        event, p, s, f, w = HEAD.unpack_from(record)
        assert p & 63 == s & 63 == f & 63 == w & 63 and p & 4095 == w & 4095
        self.row[event] = (p & 63, p >> 6 & 63, p >> 12, s >> 6 & 63, s >> 12,
                           f >> 6 & 63, f >> 12, w >> 12)

    def hexdigest(self):
        return self.h.hexdigest()


def parent():
    path = HERE.parent/"results.json"
    assert digest(path) == PARENT
    ref = load(path)
    assert digest(HERE.parent/"timing.py") == ref["timing"]["reader"]
    return ref


def extract(b, dest):
    ref = parent()
    data = Training(b)
    assert data.inputs == ref["inputs"]
    dest.mkdir(parents=True, exist_ok=False)
    keys, progress = Keys(), {}
    stream = observations(data, [{} for _ in NAMES], keys, progress)
    vocabulary, pairs, bands = set(), set(), Counter()
    offset = 1
    with (dest/"cases.bin").open("xb") as out:
        for i, (row, resolved) in enumerate(zip(data.rows, stream, strict=True), 1):
            positions = []
            used = set()
            for t, y in enumerate(row):
                if offset+t in keys.row and y in vocabulary and y not in used and (row[t-1], y) not in pairs:
                    assert t and row[t-1] in vocabulary and y <= len(vocabulary)
                    positions.append(t)
                used.add(y)
            for t, (band, _) in zip(positions, resolved, strict=True):
                out.write(ITEM.pack(i, *keys.row[offset+t], row[t], band, len(vocabulary)))
                bands[BANDS[band]] += 1
            keys.row.clear()
            vocabulary.update(row)
            pairs.update(zip(row, row[1:]))
            offset += len(row)+1
    assert keys.hexdigest() == ref["timing"]["snapshots"]
    assert bands == ref["timing"]["bands"] and progress["events"] == offset-1
    assert (dest/"cases.bin").stat().st_size == ITEM.size*sum(bands.values())
    receipt = dict(parent=PARENT, plan=digest(HERE/"PLAN.md"), reader=digest(Path(__file__)),
                   rows=len(data.rows), cases=digest(dest/"cases.bin"), bands=bands, snapshots=keys.hexdigest())
    save(dest/"cases.json", receipt)
    print(receipt)


def check(dest):
    ref, info = parent(), load(dest/"cases.json")
    assert info["parent"] == PARENT and info["reader"] == digest(Path(__file__))
    assert info["plan"] == digest(HERE/"PLAN.md")
    assert info["snapshots"] == ref["timing"]["snapshots"] and info["bands"] == ref["timing"]["bands"]
    assert info["cases"] == digest(dest/"cases.bin")
    return info


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB frozen.py BUILD_ROOT NEW_OUTPUT_DIR")
    extract(*map(Path, sys.argv[1:]))
