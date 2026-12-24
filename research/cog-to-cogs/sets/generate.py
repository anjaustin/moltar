"""Standalone GEN with an optional one-time forecast from frozen MEM."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import ARMS, digest, evaluate, load, parent, scoring, tape
from record import ABSENT, MEM, handoffs, parts, responses, send, write


def generate(b, run, prompts, arm="growing", handoff=False, seed=1):
    if arm not in (*ARMS, "off") or not 0 < seed < 2**32:
        raise ValueError("Unknown reader or invalid draw seed")
    ordered = parent(b)/"one"
    seal = load(run/"sealed.json")
    gen = load(ordered/"sealed.json")
    vocab = tape(b)/"vocab.json"
    expected = {ordered/"sealed.json": seal["inputs"]["ordered"],
                vocab: load(parent(b)/"run/sealed.json")["inputs"]["tape"]["vocab"]}
    expected.update({run/k: seal["files"][k] for k in ("sets", "sets.bin")})
    expected.update({ordered/k: gen["files"][k] for k in ("model.bin", "types.bin")})
    expected[parent(b)/"run/sealed.json"] = gen["inputs"]["parent"]
    if handoff:
        doc = b/"wikitext2-document"
        doc_seal = load(doc/"run/sealed.json")
        if doc_seal["inputs"]["tape"]["train_bin"] != seal["inputs"]["train"]:
            raise ValueError("Mismatched training tape")
        expected[doc/"run/fabric"] = doc_seal["build"]["fabric"]
        expected.update({doc/"run"/MEM/k: doc_seal["arms"][MEM]["hashes"][k]
                         for k in ("state.bin", "pooled.bin", "document.bin")})
    for path, value in expected.items():
        if digest(path) != value:
            raise ValueError(f"Changed input: {path}")
    prompts = list(prompts)
    raw = [p.encode() for p in prompts]
    tokens = list(map(parts, raw))
    with TemporaryDirectory(dir=run) as folder:
        folder = Path(folder)
        first = [ABSENT]*len(tokens)
        if handoff:
            ids = {w.encode(): i for i, w in enumerate(load(vocab)) if i}
            with (folder/"ids").open("xb") as f:
                for text in raw:
                    write(f, (*scoring.ids(text, ids, b" "), 0))
            first = handoffs(doc, folder/"ids", folder/"forecast", tokens)
        with (folder/"in").open("xb") as f:
            for q, opening in zip(tokens, first, strict=True):
                write(f, [opening])
                send(f, q)
        evaluate(b, run, folder/"in", folder/"out", arm, seed)
        result = []
        for q, start, seq in zip(prompts, first, responses(folder/"out"), strict=True):
            words = [w for _, _, w in seq[:-1]]
            result.append(dict(prompt=q, generated=(" " if q and words else "")+" ".join(words),
                               arm=arm, seed=seed, used_mem=start != ABSENT,
                               emitted_units=len(words), status="end"))
        return result


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable assertions")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("build", type=Path)
    cli.add_argument("run", type=Path)
    cli.add_argument("--arm", choices=(*ARMS, "off"), default="growing")
    cli.add_argument("--handoff", action="store_true")
    cli.add_argument("--seed", type=int, default=1)
    cli.add_argument("--prompt", required=True)
    args = cli.parse_args()
    print(json.dumps(generate(args.build, args.run, [args.prompt], args.arm, args.handoff, args.seed)[0],
                     ensure_ascii=False, indent=2))
