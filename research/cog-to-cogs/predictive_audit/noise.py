"""Flip each training outcome separately, measuring the fixed hidden-bit circuit."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "hidden-consequence"
sys.path.insert(0, str(STUDY))
import predict


def teacher_labels(keys, words):
    for word in words:
        observed = []
        for key in keys:
            state = 0
            for x in word:
                state = key[5*state + 1 + x]
            observed.append(key[5*state])
        yield int.from_bytes(bytes(observed), "little")


def readback(planes, high):
    """Read every trained word on the resulting tables, in 585 parallel lanes."""
    states = [(0, 0)]
    for low, top in states:
        if len(states) == 341:
            break
        for x in range(4):
            result = [0, 0]
            for s in range(4):
                match = (low if s & 1 else high ^ low) & (top if s & 2 else high ^ top)
                for k in (0, 1):
                    result[k] |= match & planes[8*s + 2*x + k]
            states.append(tuple(result))
            yield result[0]


def first_error(key, table):
    rows = [tuple((table >> (8*s+2*x)) & 3 for x in range(4)) for s in range(4)]
    queue, seen = [(0, 0, "")], {(0, 0)}
    for teacher, reader, word in queue:
        if key[5*teacher] != reader & 1:
            return word
        for x, dest in enumerate(rows[reader]):
            pair = key[5*teacher+1+x], dest
            if pair not in seen:
                seen.add(pair)
                queue.append((*pair, word+str(x)))
    return None


def decode(planes, n):
    for bits in zip(*(value.to_bytes(n, "little") for value in planes)):
        assert max(bits) <= 1
        yield sum(v << k for k, v in enumerate(bits))


def run():
    raw = (STUDY/"results.json").read_bytes()
    assert sha256(raw).hexdigest() == "9c2803d18bac7a3b57aece08cb5795f3dc5125724b1a074619d699cf6f8ce99c"
    panel = json.loads(raw)["records"]
    keys = [bytes.fromhex(k) for k in sorted(panel)]
    fits = [panel[k.hex()][0] for k in keys]
    n = len(keys)
    words = tuple(w for d in range(1, 5) for w in product(range(4), repeat=d))
    assert n == 585 and words == predict.WORDS and len(words) == 340
    truth = list(teacher_labels(keys, words))
    high = int.from_bytes(b"\1"*n, "little")
    circuit = predict.learner()
    clean = circuit.run(truth, high)
    assert len(clean) == 40 and list(decode(clean, n)) == fits
    assert list(readback(clean, high)) == truth
    assert all(first_error(k, f) is None for k, f in zip(keys, fits))
    summary, witness, receipt = {i: Counter() for i in range(1, 5)}, {}, sha256()
    for i, damaged in enumerate(words):
        labels = truth.copy()
        labels[i] ^= high
        planes = circuit.run(labels, high)
        output = list(readback(planes, high))
        assert len(output) == len(labels)
        bad, bad_clean = 0, 0
        for given, original, observed in zip(labels, truth, output):
            bad |= given ^ observed
            bad_clean |= original ^ observed
        stats = summary[len(damaged)]
        for j, fit in enumerate(decode(planes, n)):
            changed = fit ^ fits[j]
            first = first_error(keys[j], fit)
            matches_input = not (bad >> (8*j)) & 1
            matches_truth = not (bad_clean >> (8*j)) & 1
            assert matches_truth == (first is None or len(first) > 4)
            assert not matches_input or first == "".join(map(str, damaged))
            assert first is None or changed & 0xffffffff
            receipt.update(fit.to_bytes(5, "little"))
            stats.update(fits=1, probes_changed=int(changed >> 32 != 0),
                         table_changed=int(bool(changed & 0xffffffff)),
                         behavior_changed=int(first is not None),
                         fits_damaged=int(matches_input), fits_clean=int(matches_truth))
            if first is not None:
                stats[f"first_at_{len(first)}"] += 1
                kind = "fits_damage" if matches_input else "misses_damage"
                witness.setdefault(kind, dict(teacher=keys[j].hex(), flipped="".join(map(str, damaged)),
                                              first_error=first, clean=fits[j], altered=fit))
    totals = Counter()
    for counts in summary.values():
        totals.update(counts)
    assert totals["fits"] == 340 * n
    return dict(clean=n, by_length=summary, totals=totals, examples=witness,
                fits_sha256=receipt.hexdigest())


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated or not sys.flags.no_site:
        raise SystemExit("Run python3 -IBS noise.py")
    print(json.dumps(run(), indent=2, sort_keys=True))
