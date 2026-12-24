"""Generate from a sealed model without access to the validation set."""
from argparse import ArgumentParser, ArgumentTypeError
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit import digest, load, scoring, write
from record import ABSENT, MEM, free, handoffs, parts, responses, send

ARMS = ("single-handoff", "single", "corpus")


def seed_value(value):
    seed = int(value)
    if not 0 < seed < 2**32:
        raise ArgumentTypeError("seed must be a nonzero unsigned 32-bit word")
    return seed


def generate_batch(tape, doc, base, prompts, arm="single-handoff", seed=1):
    """Run each prompt with a fresh sequence and the same initial seed."""
    if arm not in ARMS:
        raise ValueError(f"Unknown generator: {arm}")
    seed = seed_value(seed)
    prompts = list(prompts)
    if not prompts:
        return []
    old, new = base/"run", base/"one"
    baseline, corrected = load(old/"sealed.json"), load(new/"sealed.json")
    if corrected["inputs"]["parent"] != digest(old/"sealed.json"):
        raise ValueError("GEN checkpoints do not match")
    use_mem = arm == "single-handoff"
    folder, seal = (old, baseline) if arm == "corpus" else (new, corrected)
    expected = {folder/k: seal["files"][k] for k in ("model.bin", "types.bin", "gen")}
    expected[tape/"vocab.json"] = baseline["inputs"]["tape"]["vocab"]
    if use_mem:
        mem = load(doc/"run/sealed.json")
        if mem["inputs"]["tape"]["train_bin"] != baseline["inputs"]["tape"]["train_bin"]:
            raise ValueError("Different training tapes")
        expected[doc/"run/fabric"] = mem["build"]["fabric"]
        expected.update({doc/"run"/MEM/k: mem["arms"][MEM]["hashes"][k]
                         for k in ("state.bin", "pooled.bin", "document.bin")})
    for path, sha in expected.items():
        if digest(path) != sha:
            raise ValueError(f"Changed input: {path}")
    raw = [p.encode() for p in prompts]
    questions = [parts(p) for p in raw]
    with TemporaryDirectory(dir=base) as tmp:
        t = Path(tmp)
        forecasts = [ABSENT]*len(questions)
        if use_mem:
            vocab = {s.encode(): i for i, s in enumerate(load(tape/"vocab.json")[1:], 1)}
            with (t/"ids").open("xb") as f:
                for p in raw:
                    write(f, (*scoring.ids(p, vocab, b" "), 0))
            forecasts = handoffs(doc, t/"ids", t/"forecast", questions)
        with (t/"in").open("xb") as f:
            for first, q in zip(forecasts, questions, strict=True):
                write(f, (first,))
                send(f, q)
        free(folder, t/"in", t/"out", "corpus" if arm == "corpus" else "history", seed)
        results = []
        for prompt, first, answer in zip(prompts, forecasts, responses(t/"out"), strict=True):
            units = [s for _, _, s in answer[:-1]]
            results.append(dict(prompt=prompt, arm=arm, seed=seed, used_mem=first != ABSENT,
                                status="end", emitted_units=len(units),
                                generated=(" " if prompt and units else "")+" ".join(units)))
        return results


def generate(tape, doc, base, prompt, arm="single-handoff", seed=1):
    return generate_batch(tape, doc, base, [prompt], arm, seed)[0]


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable assertions")
    p = ArgumentParser(description=__doc__)
    for name in ("tape", "document_root", "base"):
        p.add_argument(name, type=Path)
    p.add_argument("--prompt", required=True)
    p.add_argument("--seed", type=seed_value, default=1)
    p.add_argument("--arm", choices=ARMS, default="single-handoff")
    args = p.parse_args()
    print(json.dumps(generate(args.tape, args.document_root, args.base, args.prompt, args.arm, args.seed), indent=2))
