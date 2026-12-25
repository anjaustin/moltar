"""Recompute the four divisions and the literal counts with the original Python math."""
from array import array
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
from struct import unpack
import sys

HERE = Path(__file__).resolve().parent
# The older document compiler imports its parent under the name 'build'.
spec = importlib.util.spec_from_file_location("dialogue_build", HERE/"build.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
sys.path[:0] = [str(build.SETS), str(build.SETS.parent/"probability")]
from verify import recordings
sys.path.append(str(HERE.parents[1]/"hierarchy/formation"))
from partition import ITEM, learn, leaf
from record import ABSENT
from fit import topic


def vocabulary(path):
    return [None]+["".join(chr(c-1) for c in word) for word in topic.rows(path/"types.bin")]


def readout(path, words):
    with (path/"broad.bin").open("rb") as f:
        stops = unpack("<6I", f.read(24))
        assert "".join(words[i] for i in stops) == ".?!,;:"
        tree = {}
        for k in range(16):
            j, cut = unpack("<II", f.read(8))
            if j:
                tree[k] = j-1, cut
        kinds = unpack("<32I", f.read(128))
        n, v = unpack("<II", f.read(8))
        assert v+1 == len(words)
        counts = []
        for k in range(32):
            assert unpack("<Q", f.read(8))[0] == v+1
            a = array("I")
            a.fromfile(f, v+1)
            assert a.count(0)+kinds[k] == len(a)
            counts.append(a)
        assert not f.read(1)
    return tree, kinds, n, counts


def partitions(path, words):
    tree, kinds, n, counts = readout(path, words)
    items = (path/"cases.bin").read_bytes()
    groups, bands = defaultdict(lambda: [0]*5), Counter()
    for record in ITEM.iter_unpack(items):
        groups[record[1:9]][record[10]] += 1
        bands[record[10]] += 1
    assert sum(bands.values()) == n
    expected = learn(groups, (1, 2, 3, 4))
    assert tree == expected
    for record in ITEM.iter_unpack(items):
        y = record[9]
        assert 0 < y <= record[11]
        for k in (0, leaf(expected, record[1:9])):
            assert counts[k][y] > 0
            counts[k][y] -= 1
    assert not any(map(any, counts))
    return dict(tree=tree, cases=n, bands=bands, distinct=kinds[0], tuples=len(groups),
                vocabulary=len(words)-1, model=build.digest(path/"broad.bin"))


def lines(story):
    out, line = [], []
    for w in build.tokens(story):
        line.append(w)
        if w in (".", "?", "!"):
            out.append(line)
            line = []
    if line:
        out.append(line)
    return out


class Evidence:
    """Independently sum every sentence intersection, without using postings."""
    def __init__(self, story):
        self.lines = lines(story)
        self.sets = list(map(set, self.lines))
        counts = Counter(w for line in self.sets for w in line)
        self.w = {w: len(self.lines).bit_length()-n.bit_length() for w, n in counts.items()}
        self.q = self.a = [0]*len(self.lines)

    def add(self, old, text, decay):
        keys = set(text)
        return [x//decay+sum(self.w[w] for w in keys & s) for x, s in zip(old, self.sets, strict=True)]

    def prompt(self, question, history="full"):
        if history in ("reset", "bare"):
            self.q = [0]*len(self.lines)
        self.q = self.add(self.q, question, 2)
        self.a = [v//2 if history == "full" else 0 for v in self.a]
        scores = [x+y for x, y in zip(self.q, self.a, strict=True)]
        i = scores.index(max(scores)) if history != "bare" and any(scores) else ABSENT
        return i, ([] if i == ABSENT else self.lines[i])+["@Q"]+question+["@A"]

    def reply(self, words):
        self.a = self.add(self.a, words, 1)


def training_attention(b, out, words):
    choices = iter(memoryview((out/"attention.bin").read_bytes()).cast("I"))
    tape = topic.rows(out/"train.bin")
    counts = Counter()
    for convo in build.dataset(b, "train"):
        m = Evidence(convo["story"])
        for q, a in zip(convo["questions"], convo["answers"]["input_text"], strict=True):
            selected, p = m.prompt(build.tokens(q))
            answer = build.tokens(a)
            assert selected == next(choices)
            assert p+answer == [words[i] for i in next(tape)]
            m.reply(answer)
            counts["turns"] += 1
            counts["no_sentence"] += selected == ABSENT
    assert next(tape, None) is next(choices, None) is None
    return counts


def verify(b, out):
    seal = build.check(b, out)
    coqa = vocabulary(out/"coqa")
    results = dict(wiki=partitions(out/"wiki", build.load(build.tape(b)/"vocab.json")),
                   coqa=partitions(out/"coqa", coqa),
                   attention=training_attention(b, out/"coqa", coqa))
    stats = seal["coqa"]
    assert stats["offered"] == results["coqa"]["cases"]
    assert stats["now"] == results["coqa"]["bands"][4]
    assert stats["future"] == stats["offered"]-results["coqa"]["bands"][0]
    results.update(training=build.digest(out/"training.json"), audit=build.digest(Path(__file__)))
    build.save(out/"audit.json", results)
    print(results)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        sys.exit("python -IB audit.py BUILD_ROOT RUN")
    verify(*map(Path, sys.argv[1:]))
