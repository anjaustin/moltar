"""Independent visit counts and tabular replay of the confirmation trial."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from verify import FRAME, INPUTS, chain_counts, check_lock, checked_results, digest, episode, inventory


def chain(baseline, directory):
    signs = "".join((HERE.parent / "memory_len/cues.txt").read_text().split())[:16]
    rows = {}
    for row in baseline["arms"]["learn"]["rows"]:
        n = row["length"]
        visits = [[i for i, s in enumerate(signs, 1) if s == target] for target in "+-"]
        after = max(v[0] for v in visits)
        groups = [()]
        for group in visits:
            later = tuple(i for i in group if i > after)
            groups.extend([later[:1], later[:2]])
        for invert in groups:
            trace, losses = bytearray(), []
            bits = 0
            for k, sign in enumerate(signs, 1):
                for step in range(n+1):
                    cue = (1 if sign == "+" else -1) if step < 2 else 0
                    bits, action = chain_counts.count(bits, "cut", cue)
                    trace.extend(pack("<fffBH", 1-max(0, step-1)/n, 0., cue, action, bits))
                loss = action != int(sign == "+")
                if loss:
                    losses.append(k)
                rejected = loss ^ (k in invert)
                site = 10 if sign == "+" else 8
                old = bits >> site & 1
                bits, _ = chain_counts.count(bits, "learn" if old else "cut",
                                             0, -1 if rejected else 1)
                # Read on loss; always clear the addressed pair. A first
                # rejection also writes a one after the clear.
                drives = 2*rejected + 2 + old + (rejected and not old)
                bits ^= (drives % 2) << site
                bits ^= ((old+drives)//2 % 2) << (site+1)
                trace.extend(pack("<fffBH", 0., 0., 0., 2 if rejected else 3, bits))
            key = "-".join(map(str, (n, *invert)))
            rows[key] = dict(losses=losses, replies=bits >> 5 & 3,
                             trace=digest(trace, directory, f"{key}.zlib"))
    return rows


def sea(baseline, faults, directory):
    buttons = bytes(map(int, "".join((HERE.parent / "deep_sea/mapping.txt").read_text().split())))
    rows = {}
    for row in baseline["arms"]["linked"]["rows"]:
        n = row["size"]
        first = 2*row["failures"]+1
        tests = [c for c in faults if c["size"] == n]
        needed = {2*c["cut"]["report_episode"] for c in tests} | {first}
        memory, tentative = bytearray(n*n), bytearray(n*n)
        snapshots = {}
        original, clean = bytearray(), bytearray()
        stride = FRAME.size*(n+1)
        for k in range(1, first+12):
            if k in needed:
                snapshots[k] = memory.copy(), tentative.copy()
            chunk, won = episode(n, buttons, memory, tentative=tentative)
            assert won == int(k >= first)
            if k < first and k % 2:
                assert all(not (taps & 8) for _, _, taps in FRAME.iter_unpack(chunk))
                prior = chunk
            elif k <= first:
                if k < first:
                    assert all((a, b, c & 7) == (x, y, z & 7) for (a, b, c), (x, y, z)
                               in zip(FRAME.iter_unpack(prior), FRAME.iter_unpack(chunk)))
                original.extend(chunk)
            clean.extend(chunk)
        # Dropping the first of each pair recovers every unguarded tap.
        original.extend(original[-stride:]*(10000-row["first_win"]))
        assert sha256(original).hexdigest() == row["trace_sha256"]

        def record(key, trace, start):
            wins = [i for i in range(1, len(trace)//stride+1)
                    if FRAME.unpack_from(trace, stride*i-FRAME.size)[1] > 0]
            ref = memoryview(clean)[(start-1)*stride:(start-1)*stride+len(trace)]
            actual = trace[FRAME.size-1::FRAME.size]
            actions = ref[FRAME.size-1::FRAME.size]
            assert len(actual) == len(actions)
            rows[key] = dict(wins=len(wins), first=wins[0] if wins else None,
                             changes=sum(bool(t & 8) for t in actual),
                             different_actions=sum((a & 1) != (b & 1) for a, b in zip(actual, actions)),
                             trace=digest(trace, directory, f"{key}.zlib"))

        record(str(n), clean, 1)
        for case in tests:
            step = case["step"]
            receiver = step*(n+1)
            r, col = case["cut"]["sender"]
            for count in (0, 1, 2):
                start = first if count else 2*case["cut"]["report_episode"]
                state, pending = [x.copy() for x in snapshots[start]]
                assert (state[receiver], pending[receiver]) == ((1, 0) if count else (0, 1))
                trace, outcomes = bytearray(), []
                for i in range(12 if count else 4):
                    chunk, won = episode(n, buttons, state, tentative=pending,
                                         omit=step+1 if count == i == 0 else None,
                                         redirect=(step+1, r*n+col) if i < count else None)
                    trace.extend(chunk)
                    outcomes.append(won)
                if not count:
                    choices = [FRAME.unpack_from(trace, i*stride+step*FRAME.size) for i in range(4)]
                    assert all(p == receiver for p, _, _ in choices)
                    assert [t & 1 for _, _, t in choices] == [0, 0, 0, 1]
                elif count == 1:
                    assert state[receiver] == 1 and not pending[receiver] and all(outcomes)
                else:
                    assert state[receiver] == 2 and outcomes == [1, 1]+[0]*10
                record(f"{n}-{step}-{count}", trace, start)
    return rows


def verify(raw=None):
    expected = "07898aee228db1463677ef593d3eee6a83028c0985933303742af98bc8b9340a"
    check_lock("inputs.sha256", INPUTS)
    check_lock("confirmation.sha256", expected)
    results, files = {}, set()
    for study in ("memory_len", "deep_sea"):
        directory = raw / study if raw is not None else None
        original = checked_results(HERE.parent / study)
        if study == "memory_len":
            rows = chain(original, directory)
        else:
            faults = json.loads((HERE / "deep_sea.json").read_bytes())["cases"]
            rows = sea(original, faults, directory)
        filename = f"confirmed_{study}.json"
        doc = dict(inputs_sha256=expected, cases=rows)
        data = (json.dumps(doc, indent=2, sort_keys=True)+"\n").encode()
        assert data == (HERE / filename).read_bytes(), study
        if directory is not None:
            assert data == (directory / filename).read_bytes()
            files.add(Path(study, filename))
            files.update(Path(study, f"{key}.zlib") for key in rows)
        results[study] = rows
    if raw is not None:
        inventory(raw, files)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?")
    for name, rows in verify(parser.parse_args().raw).items():
        print(name, len(rows), "confirmation histories reconstructed")
