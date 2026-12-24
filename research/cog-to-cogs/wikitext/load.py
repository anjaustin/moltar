"""Read-only checkpoint adapter for Speaker and its existing order layer."""
from functools import lru_cache
from hashlib import file_digest
import json
from pathlib import Path
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from bank import decode, Gates, LANGUAGE
from data import FILES
from speaker import Codec, Speaker
from train import sources


class Rows:
    def __init__(self, db, size):
        self.db, self.size = db, size

    def __contains__(self, key):
        return 0 <= key < self.size

    def __iter__(self):
        return iter(range(self.size))

    @lru_cache(maxsize=1024)
    def __getitem__(self, key):
        r = self.db.execute("select best, counts, direct, transfer from rows where id=?", (key,)).fetchone()
        if r is None:
            raise KeyError(key)
        return decode(*r)


class TrainedSpeaker(Speaker):
    def __init__(self, directory):
        self.path = Path(directory)
        checkpoint = self.path/"speaker.sqlite"
        self.receipt = json.loads((self.path/"trained.json").read_bytes())
        with checkpoint.open("rb") as f:
            if file_digest(f, "sha256").hexdigest() != self.receipt["model_sha256"]:
                raise ValueError("Checkpoint digest mismatch")
        uri = checkpoint.resolve().as_uri()+"?mode=ro&immutable=1"
        self.db = sqlite3.connect(uri, uri=True)
        meta = {k:json.loads(v) for k, v in self.db.execute("select key,value from meta")}
        if any(self.receipt[k] != value for k, value in meta.items()):
            raise ValueError("Training receipt mismatch")
        if meta["inputs"]["sources"] != sources() or meta["inputs"]["train"] != FILES["train"][1]:
            raise ValueError("Model or training data has changed")
        self.g = Gates()
        self.codec = Codec(self.g, "space", (), int(meta["separator"], 16))
        self.codec.mode = meta["inputs"]["mode"]
        self.words = [None]
        self.address = {}
        for i, w in self.db.execute("select id, spelling from words order by id"):
            assert len(self.words) == i
            self.address[w] = i
            self.words.append(w)
        self.offset = len(self.words)
        self.ports = 0
        self.outputs = self.high = (1 << self.offset)-1
        self.rows = Rows(self.db, self.offset)
        self.training = self.receipt["gates"]

    def close(self):
        self.rows.__getitem__.cache_clear()
        self.db.close()


def order_sources():
    paths = (HERE/"load.py", HERE/"train_order.py", LANGUAGE/"order/ordered.py")
    hashes = {}
    for p in paths:
        with p.open("rb") as f:
            hashes[str(p.relative_to(HERE.parent))] = file_digest(f, "sha256").hexdigest()
    return hashes
