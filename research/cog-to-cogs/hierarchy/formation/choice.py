"""Factor the original literal losses over the same nested candidate sets."""
from array import array
from collections import Counter, defaultdict
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import HERE, Training, digest, parent, save
from orders import PLAN, RESULT, original
from partition import by_row, freeze, leaf

FACTORS = ("eligible", "membership", "count", "identity")


class Weights:
    """Bit i of plane j holds bit j of the count for unit i."""
    def __init__(self, counts=None):
        self.planes = []
        if counts:
            for u, n in counts.items():
                bit = 1 << u
                while len(self.planes) < n.bit_length():
                    self.planes.append(0)
                for j in range(n.bit_length()):
                    if n >> j & 1:
                        self.planes[j] |= bit

    def increment(self, bit):
        for j, mask in enumerate(self.planes):
            self.planes[j] ^= bit
            if not mask & bit:
                return
        self.planes.append(bit)

    def total(self, subset):
        return sum((mask & subset).bit_count() << j for j, mask in enumerate(self.planes))


class Past:
    """Only completed rows determine the vocabulary, tickets, pairs and row masks."""
    def __init__(self):
        self.rows, self.successors = [], defaultdict(int)
        self.tickets, self.visits = Weights(), Weights()
        self.known = self.nonempty = self.pairs = 0

    def close(self, row):
        x = whole = 0
        for y in row:
            bit = 1 << y
            if not self.successors[x] & bit:
                self.successors[x] |= bit
                self.tickets.increment(bit)
                self.pairs += 1
            if not whole & bit:
                self.visits.increment(bit)
                whole |= bit
            x = y
        self.rows.append(whole)
        self.known |= whole
        self.nonempty += bool(row)

    def proposed(self, eligible, winner):
        # A unit has positive weight iff its visit count has smaller
        # bit length than the number of nonempty completed rows.
        j = self.nonempty.bit_length()-1
        equal_width = self.visits.planes[j] if len(self.visits.planes) > j else 0
        return eligible & self.rows[winner] & ~equal_width


def groups(block, past):
    frozen = {}
    for name, spec in block["partition"].items():
        tree = {int(k): v for k, v in spec["nodes"].items()}
        tables, desc = freeze(tree, past)
        assert desc["readout"] == spec["readout"]
        stats = {k: (Weights(c), c, n, d) for k, (_, c, n, d) in tables.items()}
        # With no history use the base distribution alone.
        frozen[name] = tree, stats or {1: (Weights(), Counter(), 0, 1)}
    return frozen


def masses(db, frozen, base, counts, size, x, y, eligible, part, same, v):
    """Unnormalized integer masses for V, E, A, F and the singleton."""
    bit = 1 << y
    yield "tickets", (db.pairs, db.tickets.total(eligible), db.tickets.total(part),
                      db.tickets.total(same), db.tickets.total(bit))
    b = size+v
    a1 = base.total(eligible)+eligible.bit_count()
    a2 = base.total(part)+part.bit_count()
    a3 = (counts[y]+1)*same.bit_count()
    for name, (tree, stats) in frozen.items():
        local, words, n, d = stats[leaf(tree, x)]
        yield name, ((n+d)*b, b*local.total(eligible)+d*a1, b*local.total(part)+d*a2,
                     b*local.total(same)+d*a3, b*words[y]+d*(counts[y]+1))


def account(ledger, distribution, same_size, count):
    for name, chain in distribution:
        assert all(0 < a <= b for a, b in zip(chain[1:], chain))
        if not count and name != "tickets":
            assert chain[-2] == chain[-1]*same_size
        book = ledger[name]
        for k, a, b in zip(FACTORS, chain[1:], chain[:-1], strict=True):
            book[k].append(-log2(a/b))
        book["literal"].append(-log2(chain[-1]/chain[0]))
        if same_size > 1 and count:
            book["positive_multiple"].append(book["identity"][-1])
            book["uniform_positive_multiple"].append(log2(same_size))


def run(b, folder, out):
    result = original(folder)
    data = Training(b)
    assert data.inputs == parent()["inputs"]
    cases = by_row(folder/"cases.bin", len(data.rows))
    log = data.commitments()
    db, history, counts = Past(), [], Counter()
    summaries = {k: Counter() for k in ("inside", "outside")}
    ledgers = {k: defaultdict(lambda: defaultdict(lambda: array("d"))) for k in summaries}
    for block in result["blocks"]:
        assert len(history) == block["earlier_cases"] == sum(counts.values())
        frozen = groups(block, history)
        base = Weights(counts)
        equal = defaultdict(int)
        for u, n in counts.items():
            equal[n] |= 1 << u
        # The masks for positive counts are disjoint. Their complement
        # also covers units first added to the vocabulary in this block.
        base_support = sum(equal.values())
        assert base_support.bit_count() == len(counts)
        new = []
        for i in range(block["after"], block["through"]):
            row, pending = data.rows[i], iter(next(cases))
            known = db.known.bit_count()
            assert db.known == (1 << (known+1))-2
            prefix = last = 0
            for y in row:
                peak, winner, length, mass, *_ = next(log)
                bit = 1 << y
                if mass and db.known & bit and not (prefix | db.successors[last]) & bit:
                    x, literal, band, v = next(pending)
                    assert last and literal == y and v == known and winner < i
                    assert x[:3] == (mass.bit_length(), prefix.bit_count().bit_length(), peak.bit_length())
                    assert x[-1] == db.successors[last].bit_count().bit_length()
                    eligible = db.known & ~(prefix | db.successors[last])
                    proposed = db.proposed(eligible, winner)
                    assert proposed.bit_count() == length and db.tickets.total(proposed) == mass
                    hit = bool(proposed & bit)
                    assert hit == (band == 4)
                    part = proposed if hit else eligible ^ proposed
                    same = part & (equal[counts[y]] if counts[y] else ~base_support)
                    assert same & bit
                    k = "inside" if hit else "outside"
                    size = same.bit_count()
                    summaries[k].update(cases=1, multiple=int(size > 1), unseen=int(not counts[y]),
                                        positive_multiple=int(bool(counts[y]) and size > 1))
                    dist = masses(db, frozen, base, counts, len(history), x, y, eligible, part, same, v)
                    account(ledgers[k], dist, size, counts[y])
                    new.append((x, y, band))
                prefix |= bit
                last = y
            next(log)  # row END
            assert next(pending, None) is None
            db.close(row)
        assert len(new) == block["scored"]
        history.extend(new)
        counts.update(y for _, y, _ in new)
    assert next(log, None) is None and next(cases, None) is None
    assert db.tickets.total(db.known) == db.pairs == data.stats["tickets"]
    assert len(history) == result["cases"] and summaries["inside"]["cases"] == data.stats["now"]
    errors, bits = [], {}
    for key, ledger in ledgers.items():
        bits[key] = {}
        for name, entries in ledger.items():
            assert len(entries["literal"]) == summaries[key]["cases"]
            assert len(entries["positive_multiple"]) == summaries[key]["positive_multiple"]
            totals = {k: fsum(v) for k, v in entries.items()}
            errors.append(abs(totals["literal"]-fsum(totals[k] for k in FACTORS)))
            bits[key][name] = totals
    for name, expected in result["bits"].items():
        errors.append(abs(fsum(s[name]["literal"] for s in bits.values())-expected["literal"]))
    assert max(errors) < 1e-8
    save(out, dict(reader=digest(Path(__file__)), original=RESULT, plan=PLAN,
                   orders=digest(HERE/"orders.py"), cases=summaries, bits=bits, max_error=max(errors)))
    print(summaries, max(errors), digest(out))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB choice.py BUILD_ROOT OUTPUT_DIR NEW_RECEIPT")
    run(*map(Path, sys.argv[1:]))
