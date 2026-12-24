"""Raw training tape and shared binary I/O. The reader never fits on validation."""
from array import array
from hashlib import file_digest
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WIKI = HERE.parent/"wikitext"
sys.path[:0] = [str(WIKI), str(HERE.parent/"write-control")]
from bank import Counters
from data import CONFIG, DATASET, FILES, REVISION, records
from speaker import Codec


def digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def sources(names):
    return {str(p.relative_to(ROOT)):digest(p) for p in names}


def framing():
    return sources([HERE/"PLAN.md", HERE/"stream.py", WIKI/"bank.py", WIKI/"data.py",
                    HERE.parent/"language"/"gates.py", HERE.parent/"language"/"speaker.py",
                    HERE.parent/"generation"/"pulse.py"])


def save(path, obj):
    with path.open("x") as f:
        print(json.dumps(obj, sort_keys=True, indent=2), file=f)


def load(path):
    return json.loads(path.read_bytes())


def write(f, values):
    a = array("I", values)
    if sys.byteorder != "little" or a.itemsize != 4:
        raise RuntimeError("The native simulator requires little-endian 32-bit tape words")
    f.write(a.tobytes())


def prepare(directory, out):
    import pyarrow
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter_ns()
    inputs = dict(dataset=DATASET, revision=REVISION, config=CONFIG, train=FILES["train"][1],
                  python=sys.version.split()[0], pyarrow=pyarrow.__version__, sources=framing())
    save(out/"input.json", inputs)
    texts = records(directory, "train")
    codec = Codec(Counters(), "learn", texts, None)
    vocab = {}
    units = 0
    with (out/"train.bin").open("xb") as f:
        for text in texts:
            parts = codec.split(text)[0]
            assert codec.delimiter.join(parts) == text
            ids = [vocab.setdefault(w, len(vocab)+1) for w in parts]
            write(f, (*ids, 0))
            units += len(ids)
    # ID 0 is reserved for END. Spellings are first-appearance ordered.
    save(out/"vocab.json", [None]+[w.decode() for w in vocab])
    assert inputs["sources"] == framing()
    receipt = dict(inputs=inputs, separator=codec.delimiter.hex(), rows=len(texts),
                   bytes=sum(map(len, texts)), vocabulary=len(vocab), units=units,
                   events=units+len(texts), train_bin=digest(out/"train.bin"),
                   vocab=digest(out/"vocab.json"), elapsed_ns=perf_counter_ns()-start,
                   peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    save(out/"prepared.json", receipt)
    print(receipt)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB stream.py DATASET_DIR NEW_TAPE_DIR")
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
