"""Repeat one four-way assignment fit without writing any weights."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import collect, d, fit, p, start, t, vector_hash


def replay(lab, seed):
    tok, bank, data, screen, maps, context = start(lab)
    target = d.SKILLS[0]
    assert seed in d.SEEDS
    names = [f"{target}.{seed}.{arm}" for arm in d.ARMS]
    folder = lab / "records"
    fit_record = p.read(folder / f"train-{target}-{seed}.jsonl")
    eval_record = p.read(folder / f"eval-{target}-{seed}.jsonl")
    for record in (fit_record, eval_record):
        assert record["names"] == names and all(record[k] == v for k, v in context.items())
    for version, block in enumerate(screen["outputs"]):
        rows = d.screen_rows(d.problems(), version)
        for row, greedy, group in zip(rows, block["greedy"], block["draws"]):
            for reply in (greedy, *group):
                assert p.record(tok, row, reply["ids"]) == reply
    print("All screening replies agree with tokenizer and checker.", flush=True)
    matrix = t.stack([maps[name] for name in names])
    vec, steps, norms, seconds = fit(bank, tok, d.training(data, target), matrix, seed)
    assert vector_hash(vec) == fit_record["vectors"]
    assert steps == fit_record["steps"] and norms == fit_record["norms"]
    print("Four fits matched all draws, gradient norms, weights and update norms in",
          round(seconds, 2), "s.", flush=True)
    test = collect(bank, tok, d.evaluation(data))
    assert test["ids"] == eval_record["ids"] and test["pieces"] == eval_record["pieces"]
    bank.finish(screen["meta"]["base"])
    print("All evaluation tokens and frozen parameters matched in", round(test["seconds"], 2), "s.")


if __name__ == "__main__":
    replay(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else d.SEEDS[0])
