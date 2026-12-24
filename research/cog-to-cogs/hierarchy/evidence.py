"""Read the original training rows and the immutable pre-observation set proposals."""
from pathlib import Path
from struct import iter_unpack
import sys

HERE = Path(__file__).resolve().parent
SETS = HERE.parent/"sets"
sys.path.insert(0, str(SETS))
from verify import ABSENT, Cache, Index, digest, load, save, scoring, tape, topic
from run import sources

SEAL = "3311d5310f33dc37e7159e0dc2bb8c871af8fb49d2f413d7eff45f0b5434373a"


class Training:
    def __init__(self, b):
        base = b/"wikitext2-sets"
        self.log = base/"commits.bin"
        assert digest(base/"sealed.json") == SEAL
        seal = load(base/"sealed.json")
        self.stats = seal["stats"]
        train, vocab = tape(b)/"train.bin", tape(b)/"vocab.json"
        assert digest(train) == seal["inputs"]["train"]
        assert digest(self.log) == seal["files"]["commits.bin"]
        assert self.log.stat().st_size == 40*self.stats["events"]
        self.words = load(vocab)
        self.rows = list(topic.rows(train))
        original = scoring.records(b/"wikitext2/dataset", "train")
        for row, raw in zip(self.rows, original, strict=True):
            assert [self.words[w] for w in row] == (raw.decode().split(" ") if raw else [])
        self.sent = set(map(self.words.index, ".?!"))
        self.frag = self.sent | set(map(self.words.index, ",;:"))
        self.inputs = dict(seal=SEAL, tape=digest(train), vocabulary=digest(vocab),
                           raw=scoring.FILES["train"][1], commits=digest(self.log),
                           sources=sources([HERE/"PLAN.md", HERE/"evidence.py", SETS/"verify.py",
                                            HERE.parent/"meta-plasticity/document/topic.py",
                                            HERE.parent/"wikitext/data.py"]))

    def commitments(self):
        return iter_unpack("<10I", self.log.read_bytes())


def write_receipt(path, data, script, **results):
    save(path, dict(inputs=data.inputs, reader=digest(Path(script)), **results))
    print(path, digest(path), flush=True)
