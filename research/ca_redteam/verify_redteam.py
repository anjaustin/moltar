"""Offline only. Check the old file set, rerun attacks, replay both CPU captures."""

import hashlib
import subprocess
import sys
from collections import Counter, defaultdict

import pairs
import trial
from attack import HERE, source_check

EXPECTED = {
    "attack.py": "ee30bc2a678324795fd0bcef8650749a4b3f1fc5b50357cbddbd69d4b4918544",
    "ablation.py": "9aded58d11e084ea6f402cbb2a070af26e173eff990252041ab4b0e521480656",
}


def labeled(raw, first):
    """Use the labels emitted by C, without deriving the permutation from its seed."""
    rows = raw.decode("ascii").splitlines()
    n = 32 if first else 16
    pre = 128 if first else 256
    if len(rows) != pre+24*2*n:
        raise ValueError("length")
    lines = rows[pre:]
    out = defaultdict(list)
    occupants = Counter()
    for i in range(0, len(lines), 2):
        seen = {}
        for k in (i, i+1):
            tag, *values = lines[k].split()
            block, pos, g, side, elapsed, thread = map(int, values)
            if (tag != "ns" or divmod(k, 2*n) != (block, pos) or not 0 <= g < n or
                    side not in (0, 1) or min(elapsed, thread) <= 0):
                raise ValueError("panel")
            if not k % 2:
                occupants[g, side] += 1
            seen[g, side] = elapsed, thread
        if len(seen) != 2 or len({g for g, _ in seen}) != 1:
            raise ValueError("unmatched")
        for (group, layout), value in seen.items():
            if first:
                order, method = divmod(group, 4)
                key = (*divmod(order, 2), method, layout)
            else:
                key = group, layout
            if len(out[key]) != block:
                raise ValueError("duplicate within block")
            out[key].append(value)
    if len(occupants) != n*2 or set(occupants.values()) != {12}:
        raise ValueError("unbalanced pairs")
    return out


def main():
    print(source_check(), "prior files unchanged", flush=True)
    for script, expected in EXPECTED.items():
        raw = subprocess.check_output([sys.executable, "-B", "-S", HERE / script])
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise ValueError(f"unexpected {script}: {actual}")
        print(script, actual, flush=True)
    for checker in (trial, pairs):
        capture = checker.replay()
        raw = (checker.CAPTURE / "stdout.txt").read_bytes()
        comparisons = labeled(raw, checker is trial)
        if comparisons != capture:
            raise ValueError("independent timing readers disagree")
        print(checker.CAPTURE.name, sum(map(len, capture.values())), "panels verified", flush=True)


if __name__ == "__main__":
    main()
