"""Post-analysis: trace direct support and the first erroneous frequency override."""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import lock, save, start
from reader import corpus
from decisions import Tables, decisions


def bits(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length()-1
        mask -= low


def first_override(tables):
    for row, record in enumerate(corpus("validation"), 1):
        active, history = 0, []
        for w in record.split(b" ") if record else ():
            y = tables.id.get(w, -1)
            pred, _, direct, transfer, _ = decisions(tables, history, active)
            if w.strip() and y >= 0 and pred[0] == y and pred[-1] >= 0 and pred[-1] != y:
                assert not direct
                cue, = bits(transfer[pred[-1]])
                return dict(row=row, position=len(history), cue=cue, key=history[-1],
                            predicted=pred[-1], correct=y)
            history.append(y)
            if y > 0:
                active |= 1 << y
    raise AssertionError("Override absent")


def bridges(tables, ex):
    """Enumerate every two-step derivation of this transfer from direct links."""
    cue, key, target = ex["cue"], ex["key"], ex["predicted"]
    original = tables.votes[key][1][target]
    same, opposed = [], 0
    for k, (_, direct, _) in tables.votes.items():
        for y, mask in direct.items():
            if (mask >> cue) & 1:
                same.append((k, y, mask & original))
                opposed |= sum(direct.values()) ^ mask
    paths = [(k, y, peer) for k, y, mask in same for peer in bits(mask & ~opposed)]
    assert paths
    return paths


def examine(tables):
    ex = first_override(tables)
    paths = bridges(tables, ex)
    k, y, peer = paths[0]
    evidence = {(k, ex["cue"]):[], (k, peer):[], (ex["key"], peer):[]}
    support = defaultdict(dict)
    train = corpus("train")
    counts = Counter()
    masks = {k:d for k, (_, d, _) in tables.votes.items()}
    for row, raw in enumerate(train, 1):
        history = active = 0
        for pos, w in enumerate(raw.split(b" ") if raw else ()):
            target = tables.id[w]
            signal = masks.get(history, {}).get(target, 0) & active
            if w.strip():
                best = tables.best[history] == target
                counts.update(total=1, frequency=int(best), direct_active=int(bool(signal)),
                              correct=int(best or bool(signal)), gains=int(bool(signal) and not best))
            if signal:
                for x in bits(signal):
                    rows = support[history].setdefault(x, [0, row, False, False])
                    rows[0] += 1
                    rows[2] |= rows[1] != row
                    rows[3] |= train[rows[1]-1] != raw
                    if (history, x) in evidence:
                        evidence[history, x].append([row, pos])
            history = target
            active |= 1 << target
    # No branch that can cast a vote targets END in this particular model.
    assert all(0 not in d and 0 not in t for _, d, t in tables.votes.values())
    links = Counter()
    for key, d in masks.items():
        assert len(support[key]) == sum(v.bit_count() for v in d.values())
        for n, _, separate, distinct in support[key].values():
            assert n >= 2
            links.update(total=1, just_two=int(n == 2), one_row=int(not separate),
                         repeat_of_same_row=int(separate and not distinct),
                         different_texts=int(distinct))
    assert links["total"] == links["one_row"]+links["repeat_of_same_row"]+links["different_texts"]
    def word(i):
        return tables.words[i].decode()
    def witnesses(key, cue, target):
        points = evidence[key, cue]
        assert len(points) >= 2
        for row, pos in points:
            units = train[row-1].split(b" ")
            assert units[pos-1:pos+1] == [tables.words[key], tables.words[target]]
            assert tables.words[cue] in units[:pos]
        return dict(cue=word(cue), key=word(key), target=word(target), count=len(points),
                    distinct_rows=len(set(row for row, _ in points)), first_two=points[:2])
    trace = dict(row=ex["row"], position=ex["position"], cue=word(ex["cue"]), key=word(ex["key"]),
                 correct=word(ex["correct"]), predicted=word(ex["predicted"]),
                 paths=len(paths), distinct_peers=len({item[2] for item in paths}),
                 first_path=[witnesses(k, ex["cue"], y), witnesses(k, peer, y),
                             witnesses(ex["key"], peer, ex["predicted"])])
    return dict(links=links, train_text=counts, first_override=trace)


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = ("reader.py", "decisions.py", "support.py")
    frozen = start(out, names)
    begin = perf_counter_ns()
    result = examine(Tables())
    assert frozen == lock(names)
    save(out/"summary.json", result)
    save(out/"elapsed.json", dict(elapsed_ns=perf_counter_ns()-begin))
    print(result)
