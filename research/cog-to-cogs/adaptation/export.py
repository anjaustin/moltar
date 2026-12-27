"""Reload each final adapter against a fresh base and export text records only."""
import argparse
import csv
import gc
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot
import train
from pilot import tasks


def check_adapter(folder, record):
    assert record["files"] == {p.name: p.stat().st_size for p in folder.iterdir() if p.is_file()}
    assert record["weights_sha256"] == pilot.file_hash(folder / "adapter_model.safetensors")


def export(checkpoint, run, dest):
    tok = pilot.check_baseline(checkpoint, run)
    meta = pilot.read(run / "model_manifest.json")
    smoke = pilot.read(run / "smoke.json")
    check_adapter(run / "smoke-adapter", smoke["adapter"])
    assert pilot.file_hash(run / "merged/model.safetensors") == smoke["merged_weights_sha256"]
    baseline = pilot.read(run / "baseline.json")
    evaluation = {f"frozen-{i}": block for i, block in enumerate(baseline["runs"], 1)}
    meta["baseline_seconds"] = baseline["seconds"]
    meta["sources"]["train.py"] = pilot.file_hash(pilot.HERE / "train.py")
    adapters, steps = {}, []
    for name, *_ in train.grid():
        raw = pilot.read(run / f"{name}.json")
        assert raw["name"] == name and raw.pop("trainer") == meta["sources"]["train.py"]
        check_adapter(run / name, raw["adapter"])
        model = pilot.peft.PeftModel.from_pretrained(
            pilot.load_model(checkpoint), run / name, local_files_only=True).to(pilot.DEVICE)
        fresh, _ = pilot.evaluate(model, tok, tasks.load("dev"), ("greedy", "recommended"))
        assert fresh == raw.pop("results"), name
        del model
        gc.collect()
        pilot.torch.mps.empty_cache()
        evaluation[name] = fresh
        steps.extend(dict(name=name, **step) for step in raw.pop("steps"))
        adapters[name] = dict(raw, reload_exact=True)
        print("Reproduced both decoders:", name, flush=True)

    # Check that these particular token sequences can be reconstructed
    # one piece at a time before publishing a small offline vocabulary.
    pieces = {}
    def verify(row):
        for token in row["ids"]:
            if token not in pieces:
                pieces[token] = tok.decode([token], skip_special_tokens=False,
                                           clean_up_tokenization_spaces=False)
        assert "".join(pieces[t] for t in row["ids"] if t != tasks.EOS) == row["text"]

    for step in steps:
        for draw in step["draws"]:
            verify(draw)
    for probe in smoke["merged"]["greedy"]:
        verify(probe)
    dest.mkdir(parents=True)
    with (dest / "eval_results.csv").open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("arm", "mode", "i", "ids", "text", "grade", "repeated"))
        for name, modes in evaluation.items():
            for mode, results in modes.items():
                for row in results:
                    verify(row)
                    writer.writerow((name, mode, row["i"], " ".join(map(str, row["ids"])),
                                     row["text"], row["grade"], int(row["repeated"])))
    with (dest / "training_log.jsonl").open("xb") as f:
        for step in steps:
            f.write(tasks.encoded(step) + b"\n")
    meta["pieces"] = pieces
    pilot.write(dest / "model_manifest.json", meta)
    pilot.write(dest / "merged_model_manifest.json", smoke)
    pilot.write(dest / "adapter_config.json", adapters)
    files = sorted(dest.iterdir())
    with (dest / "records.sha256").open("x") as f:
        for path in files:
            print(pilot.file_hash(path), path.name, sep="  ", file=f)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("destination", type=Path)
    args = p.parse_args()
    export(args.checkpoint, args.run, args.destination)
