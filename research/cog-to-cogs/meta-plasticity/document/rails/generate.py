"""Generate with one observed forecast, then exclusively on the private path."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import PAIRS, digest, load, scoring
from stream import write


def generate(tape, base, run, arm, prompt):
    sealed = base/"run/sealed.json"
    record = load(run/"recordings.json")
    folder = base/"run"/arm
    expected = {run/"rails": record["build"]["binary"], sealed: record["inputs"]["sealed"],
                tape/"vocab.json": record["inputs"]["vocab"]}
    expected.update({folder/k: v for k, v in record["inputs"]["models"][arm].items()})
    for path, sha in expected.items():
        if digest(path) != sha:
            raise ValueError(f"Changed input: {path}")
    sep = bytes.fromhex(load(sealed)["inputs"]["tape"]["separator"])
    words = [None]+[s.encode() for s in load(tape/"vocab.json")[1:]]
    vocab = {w: i for i, w in enumerate(words)}
    with TemporaryDirectory(dir=run) as td:
        source, target = Path(td)/"prompt.bin", Path(td)/"response.bin"
        with source.open("xb") as f:
            write(f, (*scoring.ids(prompt.encode(), vocab, sep), 0))
        subprocess.run([run/"rails", folder, source, target], check=True)
        with target.open("rb") as f:
            status, entry, units = scoring.free_response(f)
            if f.read(1):
                raise ValueError("Unexpected additional response")
    suffix = (sep if prompt and units else b"")+sep.join(words[x] for x in units)
    return dict(arm=arm, prompt=prompt, generated=suffix.decode(), status=status,
                emitted_units=len(units), cycle_entry=entry if status == "cycle" else None)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Enable assertions")
    parser = ArgumentParser(description=__doc__)
    for name in ("tape", "document_root", "rails"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--arm", choices=PAIRS, required=True)
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.tape, args.document_root, args.rails, args.arm, args.prompt),
                     ensure_ascii=False, indent=2))
