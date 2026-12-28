"""Choose two wordings per skill using only the locked calibration questions."""
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design as d
from runtime import Bank, evaluate, ids_for, p, sample_draws, save, setup, t


def prepare(lab, *, bank=True):
    lock = d.locked()
    tok, meta = setup(lab)
    previous = p.read(d.GUIDED / "records/calibration.jsonl")
    assert all(previous["meta"][k] == v for k, v in meta.items())
    base = p.load_model(lab / "lfm")
    assert d.cases.digest(p.frozen_signature(base)) == previous["base"]
    if bank:
        base = Bank(base)
        profile = p.read(d.GUIDED / "records/profile.jsonl")
        assert base.names == profile["modules"] and base.fingerprints == profile["frames"]
    meta.update(plan=lock, base=previous["base"], screen=d.digest_file(__file__))
    return tok, base, meta


@t.no_grad()
def run(lab):
    tok, model, meta = prepare(lab, bank=False)
    model.to(p.DEVICE)
    start = perf_counter()
    results, outputs = [], []
    raw = d.problems()
    for v in range(4):
        rows = d.screen_rows(raw, v)
        ids_for(tok, rows)
        greedy = evaluate(model, tok, rows, 1, {"greedy": None})[0]["greedy"]
        rng = t.Generator().manual_seed(4001)
        draws = []
        for j in range(0, len(rows), 4):
            _, block = sample_draws(model, tok, rows[j:j+4], [rng])
            draws.extend(block[0])
        outputs.append(dict(greedy=greedy, draws=draws))
        counts = {}
        for skill in d.SKILLS:
            idx = [r["i"] for r in rows if r["family"] == skill]
            hits = sum(greedy[i]["grade"] == "correct" for i in idx)
            mixed = sum(len({a["grade"] == "correct" for a in draws[i]}) == 2 for i in idx)
            counts[skill] = dict(hits=hits, mixed=mixed)
        print(v, counts, flush=True)
        results.append(counts)
    assert d.cases.digest(p.frozen_signature(model.cpu())) == meta["base"]
    versions = d.choose(results)
    panels = d.panels(versions)
    routes = d.route(panels["profile"], [x["prompt"] for x in d.evaluation(panels)])
    save(lab / "records/screen.jsonl", dict(meta=meta, outputs=outputs, results=results,
         versions=versions, hashes={k: d.cases.digest(x) for k, x in panels.items()},
         routes=routes, seconds=perf_counter()-start))
    print("Training and paraphrase indices:", versions)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
