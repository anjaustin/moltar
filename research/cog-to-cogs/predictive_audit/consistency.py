"""Post-comparison check: could the altered lessons themselves come from ≤3 states?

Do not use the learned tables to decide this. A minimal binary-output machine
with at most three states has a unique (output, four next outputs) per state:
if two same-colored states have the same next colors, merging them is stable.
All states are accessible within two symbols. The 340 observations also
provide the signatures of every one-step successor of these access words.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def possible(signatures):
    """First 21 nodes: reset, one symbol, two symbols. Next 64: three symbols."""
    transitions = {}
    for i in range(21):
        state = signatures[i]
        children = signatures[4*i+1:4*i+5]
        if transitions.setdefault(state, children) != children or len(transitions) > 3:
            return False
    return all(s in transitions for children in transitions.values() for s in children)


def recover(signatures):
    """Scalar reconstruction from observed rows, independent of the Boolean gates."""
    probes = []
    for color in (0, 1):
        group = [r for r in signatures[:21] if r[0] == color]
        split = next((x for x in range(1, 5) if len({r[x] for r in group}) > 1), None)
        probes.append(split)
    codes = []
    for row in signatures:
        color = row[0]
        x = probes[color]
        bit = 0 if x is None else row[x] ^ (0 if color else signatures[0][x])
        codes.append(color + 2*bit)
    edges = [0]*16
    for i in reversed(range(21)):
        edges[4*codes[i]:4*codes[i]+4] = codes[4*i+1:4*i+5]
    word = sum(s << (2*i) for i, s in enumerate(edges))
    for color, x in enumerate(probes):
        if x is not None:
            word |= 1 << (31+4*color+x)
    return word, edges


def check():
    panel = (HERE.parent / "hidden-consequence/results.json").read_bytes()
    assert sha256(panel).hexdigest() == "9c2803d18bac7a3b57aece08cb5795f3dc5125724b1a074619d699cf6f8ce99c"
    keys = sorted(map(bytes.fromhex, json.loads(panel)["records"]))
    data = (HERE / "noise.json").read_bytes()
    assert sha256(data).hexdigest() == "60ce184fcdb629ba22154d25f460581000d2deb046e1a7103e9f50fc30b4816c"
    expected = json.loads(data)
    digest = sha256()
    totals, examples = Counter(), {}
    rows = []
    for key in keys:
        states = [0]
        for i in range(85):
            offset = 5*states[i]+1
            states.extend(key[offset:offset+4])
        labels = bytes(key[5*q] for q in states)
        rows.append(labels)
    for j in range(1, 341):
        for key, truth in zip(keys, rows):
            given = truth[:j] + bytes([1-truth[j]]) + truth[j+1:]
            signatures = [given[i:i+1] + given[4*i+1:4*i+5] for i in range(85)]
            feasible = possible(signatures)
            fit, edges = recover(signatures)
            digest.update(fit.to_bytes(5, "little"))
            observed = [0]
            for i in range(85):
                offset = 4*observed[i]
                observed.extend(edges[offset:offset+4])
            playback = bytes(s & 1 for s in observed)
            assert not feasible or playback == given
            if playback == given:
                kind = "within_bound" if feasible else "outside_bound"
                totals[kind] += 1
                examples.setdefault(kind, dict(teacher=key.hex(), flipped_breadth_first_index=j))
            elif playback == truth:
                totals["original_lessons"] += 1
            else:
                totals["neither"] += 1
    assert digest.hexdigest() == expected["fits_sha256"]
    assert sum(totals.values()) == expected["totals"]["fits"]
    assert totals["original_lessons"] == expected["totals"]["fits_clean"]
    assert totals["within_bound"] + totals["outside_bound"] == expected["totals"]["fits_damaged"]
    return dict(totals=totals, examples=examples, fits_sha256=digest.hexdigest())


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    print(json.dumps(check(), indent=2, sort_keys=True))
