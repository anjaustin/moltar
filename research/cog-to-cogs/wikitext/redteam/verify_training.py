"""Reconstruct every learned association from raw records by cue and context."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import sys
from time import perf_counter_ns

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pins import lock, save, start
from reader import MODEL, connect, corpus, policy, rows, vocab


def bitset(values):
    return sum(1 << x for x in values)


def verify(db):
    texts = corpus("train")
    pairs = {pair for s in texts for pair in zip(s, s[1:])}
    freq = Counter(b"".join(texts))
    def score(x):
        return sum(b == x for a, b in pairs)*sum(a == x for a, b in pairs), freq[x], -x
    sep = bytes([max(freq, key=score)])
    meta = json.loads((MODEL/"trained.json").read_bytes())
    assert sep.hex() == meta["separator"]
    words = vocab(db)
    ids = {}
    sequences = []
    refs = defaultdict(list)
    for s in texts:
        seq = [ids.setdefault(w, len(ids)+1) for w in (s.split(sep) if s else [])]
        seq.append(0)
        sequences.append(seq)
        prev = 0
        for j, y in enumerate(seq):
            refs[prev].append((seq, j))
            prev = y
    assert words == [None]+list(ids) and set(refs) == set(range(len(words)))
    raw = Counter(rows=len(texts), bytes=sum(map(len, texts)), vocabulary=len(ids),
                  units=sum(len(s)-1 for s in sequences))
    contexts, observed, by_cue = {}, {}, defaultdict(list)
    training = Counter()
    for i, winner, entries, d, t in rows(db):
        examples = refs.pop(i)
        counts = Counter(seq[j] for seq, j in examples)
        assert entries == list(counts.items()) and winner == counts.most_common(1)[0][0]
        raw.update(transitions=len(examples), edges=len(counts), branching_rows=int(len(counts)>1))
        if len(counts) < 2:
            assert not d and not t
            continue
        # Count by cue. A second different successor permanently disqualifies it.
        label, repeated = {}, set()
        for seq, j in examples:
            y = seq[j]
            for x in set(seq[:j]):
                if x in label:
                    repeated.add(x)
                    if label[x] != y:
                        label[x] = -1
                else:
                    label[x] = y
        groups = defaultdict(list)
        for x in repeated:
            if label[x] >= 0:
                groups[label[x]].append(x)
                by_cue[x].append((i, label[x]))
        assert d == {y:bitset(xs) for y, xs in groups.items()}
        if not groups:
            assert not t
            continue
        # Reverse the quantifiers: look at the suggestions that actually
        # arrived on each occurrence, including repetitions within a record.
        for seq, j in examples:
            votes = [label[x] for x in seq[:j] if x in repeated and label[x] >= 0]
            if votes:
                assert set(votes) == {seq[j]}
                training["with_direct"] += 1
                training["multiple_direct_occurrences"] += len(votes) > 1
                training["first_last_disagree"] += votes[0] != votes[-1]
        seen = bitset(label)
        assert all(not (v & seen) for v in t.values())
        training["reachable_transfer_links"] += sum((v & seen).bit_count() for v in t.values())
        raw["direct_links"] += sum(map(len, groups.values()))
        observed[i] = seen
        contexts[i] = (groups, d, sum(d.values()))
    assert not refs and policy() == set(contexts)
    print("direct links and order evidence checked", dict(training), flush=True)

    # For each cue, retain its peers only if they share a prediction
    # somewhere and never predict a different value at a shared branch.
    peers = {}
    for x, uses in by_cue.items():
        same = other = 0
        for key, y in uses:
            _, masks, all_cues = contexts[key]
            same |= masks[y]
            other |= all_cues ^ masks[y]
        peers[x] = same & ~other
    for i, _, _, _, transferred in rows(db):
        if i not in contexts:
            assert not transferred
            continue
        groups, _, _ = contexts[i]
        # Opposing proposals are the union of all other groups. Use a
        # prefix and a suffix union, independent of the two-hit counters.
        proposals, earlier = {}, {}
        prefix = observed[i]
        for y, cues in groups.items():
            votes = 0
            for cue in cues:
                votes |= peers[cue]
            proposals[y] = votes
            earlier[y] = prefix
            prefix |= votes
        later = 0
        expected = {}
        for y in reversed(proposals):
            valid = proposals[y] & ~(earlier[y] | later)
            if valid:
                expected[y] = valid
            later |= proposals[y]
        assert transferred == expected
        raw["transfer_links"] += sum(v.bit_count() for v in expected.values())
    assert raw == meta["stats"]
    order = json.loads((MODEL/"order-trained.json").read_bytes())
    assert order["transitions"] == raw["transitions"]
    assert order["policies"] == len(contexts)
    assert order["witnesses"] == training["first_last_disagree"] == 0
    return dict(verified=raw, separator=sep.hex(), training=training, policies=len(contexts),
                no_direct=raw["transitions"]-training["with_direct"],
                distinct_predictive_cues=len(by_cue))


if __name__ == "__main__":
    out = Path(sys.argv[1])
    sources = ("reader.py", "verify_training.py")
    frozen = start(out, sources)
    begin = perf_counter_ns()
    with connect() as db:
        assert db.execute("pragma integrity_check").fetchone() == ("ok",)
        result = verify(db)
    assert frozen == lock(sources)
    save(out/"summary.json", result)
    save(out/"elapsed.json", dict(elapsed_ns=perf_counter_ns()-begin))
    print(result)
