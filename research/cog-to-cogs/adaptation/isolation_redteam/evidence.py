"""Standard-library audit of the fixed fits, fresh replies and switching experiment."""
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import challenge as c
from controls import calibrate, choose, prior_changes

# pilot.py prepends the parent directory, which contains another recount.py.
sys.path[:0] = [str(c.d.HERE), str(c.d.GUIDED)]
import verify as original

RECORDS = c.HERE / "records"
SEEDS = c.d.SEEDS


def ledger(folder):
    files = sorted(folder.glob("*.jsonl"))
    expected = {"replay", "probe", "frozen", "live"} | {f"eval-{s}" for s in SEEDS}
    assert {p.stem for p in files} == expected
    return "".join(f"{c.sha(path)}  {path.name}\n" for path in files)


def replay(folder):
    old = c.ARCHIVE
    assert original.entries(old) == (old / "records.sha256").read_text()
    record = c.read(folder, "replay")
    assert record["ledger"] == c.sha(old / "records.sha256")
    assert record["base"] == c.read(old, "screen")["meta"]["base"]
    assert record["source"] == c.sha(c.HERE / "rebuild.py")
    assert set(record["seeds"]) == set(map(str, SEEDS))
    prompts = c.d.training(c.original(), "sum")
    for seed in SEEDS:
        saved = record["seeds"][str(seed)]
        fit = c.read(old, f"train-sum-{seed}")
        assert saved["train"] == c.sha(old / f"train-sum-{seed}.jsonl")
        assert saved["vectors"] == fit["vectors"] and saved["norms"] == fit["norms"]
        assert saved["steps"] == c.digest(fit["steps"])
        assert 0 < saved["seconds"] < math.inf
        original.prior.check_training(prompts, fit, seed)


def probes(record, rows, frozen):
    assert record["control"] == c.sha(c.HERE / "controls.py")
    old, winners, changed = prior_changes()
    pieces, ranks = record["pieces"], record["ranks"]
    assert len(record["calibration"]) == len(old) == 48
    assert changed == record["changed"]
    assert [item[0][0] for item in record["calibration"]] == winners
    for rank in record["calibration"] + ranks:
        assert len(rank) == len({i for i, _ in rank}) == 4
        assert all(type(i) is int and 0 <= i < 65536 and str(i) in pieces and math.isfinite(v)
                   for i, v in rank)
        assert all(a[1] >= b[1] for a, b in zip(rank, rank[1:]))
    margin = calibrate(record["calibration"], pieces, changed)
    assert margin == record["margin"]
    assert len(ranks) == len(record["ids"]) == len(record["state"]) == len(rows)
    for i, (item, rank, seq, state) in enumerate(zip(rows, ranks, record["ids"], record["state"])):
        base = frozen["greedy"][i]["ids"]
        assert len(state) == 3 and all(-1.000001 <= v <= 1.000001 for v in state)
        assert rank[0][0] == base[0]
        assert seq[0] == (choose(rank, pieces, margin) if item["lexical"] else base[0])
        if seq[0] == base[0]:
            assert seq == base
    return [s[0] > max(s[1:]) for s in record["state"]]


def select(flags, active, frozen):
    return {m: [active[m][i] if on else frozen[m][i] for i, on in enumerate(flags)] for m in c.MODES}


def load(folder=RECORDS, *, seal=False):
    lock = c.locked()
    before = ledger(folder)
    path = folder / "records.sha256"
    if not seal:
        assert path.read_text() == before
    replay(folder)
    rows = c.questions()
    tokens = {}

    def read(name, source="collect"):
        record = c.read(folder, name)
        assert record["lock"] == lock and record["source"] == c.sha(c.HERE / f"{source}.py")
        assert 0 < record["seconds"] < math.inf
        for key, value in record.get("pieces", {}).items():
            assert tokens.setdefault(key, value) == value
        return record

    def decode(ids, pieces):
        assert len(ids) == len(rows)
        return [original.prior.sequence(r, seq, pieces, 8) for r, seq in zip(rows, ids)]

    def scores(record, ids):
        assert set(ids) == set(c.MODES)
        return {m: decode(block, record["pieces"]) for m, block in ids.items()}

    baseline = read("frozen")
    frozen = scores(baseline, baseline["ids"])
    probe = read("probe", "measure")
    flags = {k: [r[k] for r in rows] for k in ("lexical", "exact", "addition")}
    flags["state"] = probes(probe, rows, frozen)
    bias = {"greedy": decode(probe["ids"], probe["pieces"])}
    out = {"frozen": [frozen]*len(SEEDS), "bias": [bias]*len(SEEDS)}
    for name in (*c.d.ARMS, "exact", "oracle", "state"):
        out[name] = []
    for arm in c.d.ARMS:
        out[f"always-{arm}"] = []
    for seed in SEEDS:
        record = read(f"eval-{seed}")
        assert record["replay"] == c.sha(folder / "replay.jsonl") and record["seed"] == seed
        assert record["arms"] == list(c.d.ARMS) and len(record["ids"]) == 4
        for arm, ids in zip(c.d.ARMS, record["ids"]):
            active = scores(record, ids)
            out[f"always-{arm}"].append(active)
            out[arm].append(select(flags["lexical"], active, frozen))
            if arm == "direct":
                for route, key in (("exact", "exact"), ("addition", "oracle"), ("state", "state")):
                    out[key].append(select(flags[route], active, frozen))
    out["always"] = out["always-direct"]
    live = read("live")
    assert live["routes"] == list(flags) and live["seed"] == SEEDS[0]
    routed = [{m: [reply["ids"] for reply in out[name][0][m]] for m in c.MODES}
              for name in ("direct", "exact", "oracle", "state")]
    assert c.digest(routed) == live["tokens"]
    if seal:
        assert ledger(folder) == before
        with path.open("x") as output:
            output.write(before)
    return rows, out, flags


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDS
    rows, out, flags = load(folder, seal=sys.argv[2:] == ["--seal"])
    print("Verified 20 replayed fits and", len(rows), "questions;",
          len(rows)*len(c.MODES)*21, "frozen/edited replies,", len(rows), "greedy controls and",
          len(rows)*len(c.MODES)*4, "live routing checks.")
