"""Verify the new run with the standard library, including every decoded reply."""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as d
import recount as prior

RECORDS = d.HERE / "records"
load_json = prior.load_json
sha = d.digest_file


def check_screen(folder):
    record = load_json(folder, "screen")
    meta = record["meta"]
    assert meta["plan"] == d.locked() and meta["screen"] == sha(d.HERE / "screen.py")
    previous = load_json(d.GUIDED / "records", "calibration")
    assert meta["base"] == previous["base"]
    inventory = {"dtype", "architecture", "modules", "parameters", "targets"}
    assert {k: v for k, v in meta.items() if k not in ("base", "plan", "screen")} == {
        k: v for k, v in previous["meta"].items() if k not in inventory}
    assert meta["freeze"] == d.cases.locked()
    assert len(record["outputs"]) == len(record["results"]) == 4
    raw = d.problems()
    for v, block in enumerate(record["outputs"]):
        rows = d.screen_rows(raw, v)
        assert len(rows) == len(block["greedy"]) == len(block["draws"]) == 64
        for skill in d.SKILLS:
            mixed = hits = 0
            for row in (r for r in rows if r["family"] == skill):
                i = row["i"]
                greedy, draws = block["greedy"][i], block["draws"][i]
                assert len(draws) == 4
                for reply in (greedy, *draws):
                    ids = reply["ids"]
                    limit = 8 if reply is greedy else 2
                    assert i == reply["i"] and 0 < len(ids) <= limit
                    ended = ids[-1] == prior.tasks.EOS
                    assert prior.tasks.EOS not in ids[:-1] and (ended or len(ids) == limit)
                    assert reply["grade"] == prior.tasks.score(row, reply["text"], ended)
                    assert reply["repeated"] == prior.tasks.repeated(ids[:-1] if ended else ids)
                hits += greedy["grade"] == "correct"
                mixed += 0 < sum(x["grade"] == "correct" for x in draws) < 4
            assert record["results"][v][skill] == dict(hits=hits, mixed=mixed)
    assert record["versions"] == d.choose(record["results"])
    data = d.panels(record["versions"])
    assert {k: d.cases.digest(rows) for k, rows in data.items()} == record["hashes"]
    rows = d.evaluation(data)
    assert record["routes"] == d.route(data["profile"], [r["prompt"] for r in rows])
    return data, record["routes"]


def check_maps(folder):
    record = load_json(folder, "maps")
    assert record["source"] == sha(d.HERE / "subspace.py")
    assert record["screen"] == sha(folder / "screen.jsonl")
    original = load_json(d.GUIDED / "records", "profile")
    assert record["blocks"] == original["blocks"] and record["frames"] == original["frames"]
    assert len(record["nll"]) == 128 and all(0 <= x < math.inf for x in record["nll"])
    assert set(record["gradients"]) == {"bind", "sum", "copy"}
    for k, g in record["gradients"].items():
        assert len(g) == (32 if k == "copy" else 48)
        assert all(len(row) == 64 and all(map(math.isfinite, row)) for row in g)
    maps = record["maps"]
    assert len(maps) == len(d.SKILLS)*len(d.SEEDS)*len(d.ARMS)
    for skill in d.SKILLS:
        for arm in d.ARMS:
            records = [maps[f"{skill}.{seed}.{arm}"] for seed in d.SEEDS]
            expected = 1 if arm in ("protected", "direct") else len(d.SEEDS)
            assert len({r["projection"] for r in records}) == expected
            for x in records:
                assert set(x["capture"]) == set(record["gradients"])
                assert all(0 <= a <= 1.000001 for a in x["capture"].values())
                assert 0 <= x["overlap"] <= 1.000001 and 0 <= x["leakage"] <= 1.000001
                if arm == "protected":
                    assert x["leakage"] < 1e-6
                if arm == "direct":
                    assert abs(x["overlap"]-1) < 1e-6
    for seed in d.SEEDS:
        assert maps[f"bind.{seed}.random"]["projection"] == maps[f"sum.{seed}.random"]["projection"]
    return record


def combine(routes, frozen, active):
    """Use only the locked route to choose a complete response from a policy."""
    assert len(routes) == len(frozen["greedy"])
    return {mode: [active.get(route, frozen)[mode][i] for i, route in enumerate(routes)]
            for mode in d.MODES}


def entries(folder):
    stems = {"screen", "maps", "baseline", "switches"}
    stems.update(f"{stage}-{target}-{seed}" for stage in ("train", "eval")
                 for target in d.SKILLS for seed in d.SEEDS)
    assert {x.stem for x in folder.glob("*.jsonl")} == stems
    return "".join(f"{sha(f)}  {f.name}\n" for f in sorted(folder.glob("*.jsonl")))


def load(folder=RECORDS, *, seal=False):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ledger = folder / "records.sha256"
    before = entries(folder)
    if not seal:
        assert ledger.read_text() == before
    data, routes = check_screen(folder)
    rows = d.evaluation(data)
    maps = check_maps(folder)
    context = dict(source=sha(d.HERE / "experiment.py"), maps=sha(folder / "maps.jsonl"))
    outputs, training, vocab = {}, {}, {}

    def validate(record):
        assert all(record[k] == v for k, v in context.items())
        assert 0 < record["seconds"] < math.inf
        for k, v in record.get("pieces", {}).items():
            assert vocab.setdefault(k, v) == v

    def decode(results, pieces):
        assert set(results) == set(d.MODES)
        assert all(len(block) == len(rows) for block in results.values())
        return {mode: [prior.sequence(row, ids, pieces, 8) for row, ids in zip(rows, block)]
                for mode, block in results.items()}

    base = load_json(folder, "baseline")
    validate(base)
    assert base["zero_exact"]
    frozen = decode(base["ids"], base["pieces"])
    for target in d.SKILLS:
        prompts = d.training(data, target)
        for seed in d.SEEDS:
            stem = f"{target}-{seed}"
            fit = load_json(folder, "train-" + stem)
            test = load_json(folder, "eval-" + stem)
            validate(fit)
            validate(test)
            names = [f"{target}.{seed}.{arm}" for arm in d.ARMS]
            assert fit["names"] == test["names"] == names and len(test["ids"]) == 4
            assert test["train"] == sha(folder / f"train-{stem}.jsonl")
            training.update(prior.check_training(prompts, fit, seed))
            for name, result in zip(names, test["ids"]):
                outputs[name] = decode(result, test["pieces"])
    assert set(outputs) == set(training) == set(maps["maps"])
    for seed in d.SEEDS:
        for arm in ("direct", "protected"):
            active = {target: outputs[f"{target}.{seed}.{arm}"] for target in d.SKILLS}
            for target, run in active.items():
                outputs[f"{target}.{seed}.switch-{arm}"] = combine(routes, frozen, {target: run})
            if arm == "direct":
                outputs[f"both.{seed}"] = combine(routes, frozen, active)
    replay = load_json(folder, "switches")
    validate(replay)
    assert replay["names"] == [f"{target}.{d.SEEDS[0]}.{arm}" for target in d.SKILLS for arm in d.ARMS[:2]]
    live = [outputs[name.replace(".direct", ".switch-direct").replace(".protected", ".switch-protected")]
            for name in replay["names"]]
    assert replay["token_hash"] == d.cases.digest(
        [{mode: [x["ids"] for x in block] for mode, block in run.items()} for run in live])
    if seal:
        assert before == entries(folder)
        with ledger.open("x") as out:
            out.write(before)
    outputs["frozen"] = frozen
    return rows, outputs, training


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDS
    rows, outputs, logs = load(folder, seal=sys.argv[2:] == ["--seal"])
    print("Verified", len(logs), "fits,", len(logs)*256, "training draws,",
          (len(logs)+1)*len(rows)*len(d.MODES), "evaluation replies and",
          4*len(rows)*len(d.MODES), "live switch replays")
    print("Training:", sum(logs.values(), Counter()))
