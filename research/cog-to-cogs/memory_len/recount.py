"""Offline recount from the public observation contract and the recorded signs.

Use visit counts instead of a clock or transition traces from the experiment.
Optional argument: evidence directory, for byte comparisons and every CSV row.
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import zlib

HERE = Path(__file__).resolve().parent
LENGTHS = (*range(1, 11), 12, 14, 17, 20, 25, *range(30, 101, 10))


def count(bits, mode, cue, reward=None):
    """Each switch sends floor((old + visits)/2) pulses east, the rest north."""
    clear = reward is not None or mode == "erase"
    loss = reward == -1
    after = bits
    answer = 0
    selected = 0
    for sign, left, reply in ((-1, 0, 6), (1, 2, 5)):
        old = (bits >> left) & 1
        remembered = old | int(cue == sign)
        selected += remembered
        # Set (including any return), probe, loss probe, clear and its return.
        n = (cue == sign)*(1 + old) + 2 + 2*loss + clear*(2 + remembered)
        after ^= (n % 2) << left
        after ^= (((old + n)//2) % 2) << (left + 1)

        response = (bits >> reply) & 1
        answer |= response & remembered
        reads = remembered * (2 + int(loss and mode == "learn"))
        east = (response + reads)//2
        to_corner = east if reply == 6 else reads - east
        after ^= (reads % 2) << reply
        after ^= (to_corner % 2) << 7
    assert selected <= 1  # No coincident arrivals at the corner on these histories.
    return after, answer


@lru_cache(None)
def episode(mode, length, sign, bits):
    trace = bytearray()
    for choice in range(length+1):
        cue = sign if choice < 2 else 0
        t = max(0, choice-1)
        bits, action = count(bits, mode, cue)
        trace.extend(pack("<fffBB", 1 - t/length, 0, cue, action, bits))
    reward = 1 if action == int(sign > 0) else -1
    bits, _ = count(bits, mode, 0, reward)
    trace.extend(pack("<fffBB", 0, 0, 0, 3 if reward > 0 else 2, bits))
    return bits, reward, bytes(trace)


def reconstruct(mode, index, signs, raw=None):
    length = LENGTHS[index]
    bits = 160 if mode in ("given", "erase") else 0  # One pulse at site 5 visits 5 and 7.
    trace = bytearray()
    losses = []
    repeated = 0
    seen = set()
    wins = 0
    logs = {}
    if raw:
        with (raw / mode / "csv" / f"bsuite_id_-_memory_len-{index}.csv").open() as src:
            rows = list(csv.DictReader(src))
        logs = {int(row["episode"]): row for row in rows}
        assert len(logs) == len(rows) and max(logs) == len(signs)

    for n, symbol in enumerate(signs, 1):
        sign = {"-": -1, "+": 1}[symbol]
        bits, reward, chunk = episode(mode, length, sign, bits)
        trace.extend(chunk)
        if reward < 0:
            losses.append(n)
            repeated += int(sign in seen)
        else:
            wins += 1
        seen.add(sign)
        if n in logs:
            csv_row = {k: float(v) for k, v in logs.pop(n).items()}
            assert csv_row == dict(steps=n*(length+1), episode=n, episode_len=length+1,
                                   episode_return=reward, total_return=2*wins-n,
                                   total_perfect=wins, total_regret=2*len(losses))
    assert not logs
    if raw:
        assert zlib.decompress((raw / mode / f"{length}.zlib").read_bytes()) == trace
    return dict(id=f"memory_len/{index}", length=length, steps=len(signs)*(length+1),
                correct=wins, total_return=wins-len(losses), regret=2*len(losses),
                passed=8*len(losses) < 3*len(signs), losses=len(losses),
                first_loss=losses[0] if losses else None, losses_on_repeat=repeated,
                trace_sha256=sha256(trace).hexdigest())


def verify(raw=None):
    data = json.loads((HERE / "results.json").read_bytes())
    signs = "".join((HERE / "cues.txt").read_text().splitlines())
    assert len(signs) == 10_000
    assert data["signs"] == dict(negative=signs.count("-"), positive=signs.count("+"),
                                 sha256=sha256(signs.encode()).hexdigest())
    assert data["inputs_sha256"] == sha256((HERE / "inputs.sha256").read_bytes()).hexdigest()
    assert set(data["arms"]) == {"learn", "cut", "given", "erase"}
    for mode, arm in data["arms"].items():
        rows = [reconstruct(mode, i, signs, raw) for i in range(len(LENGTHS))]
        assert rows == arm["rows"], mode
        totals = {k: sum(row[k] for row in rows) for k in
                  ("steps", "correct", "losses", "losses_on_repeat", "total_return", "regret", "passed")}
        totals["episodes"] = len(rows)*len(signs)
        totals["prime_ticks"] = 2*len(rows) if mode in ("given", "erase") else 0
        totals["ticks"] = 15*(totals["episodes"] + totals["steps"]) + totals["prime_ticks"]
        totals["score"] = totals["passed"]/len(rows)
        assert totals == arm["totals"], mode
    return data["arms"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?")
    args = parser.parse_args()
    for name, arm in verify(args.raw).items():
        print(name, arm["totals"])
