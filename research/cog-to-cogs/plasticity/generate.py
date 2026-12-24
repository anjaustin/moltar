"""Read a frozen WikiText checkpoint with no teacher or length limit."""
from argparse import ArgumentParser
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import free_response, ids
from stream import digest, load, write
from train import ARMS


def generate(base, name, prompt):
    run = base/"run"
    receipt = load(run/"sealed.json")
    vocab = base/"tape/vocab.json"
    metadata = receipt["inputs"]["tape"]
    expected = {run/"fabric":receipt["build"]["fabric"], vocab:metadata["vocab"],
                run/name/"model.bin":receipt["runs"][name]["hashes"]["model.bin"]}
    for path, sha in expected.items():
        if sha != digest(path):
            raise ValueError(f"Checkpoint mismatch: {path}")
    sep = bytes.fromhex(metadata["separator"])
    words = [None]+[s.encode() for s in load(vocab)[1:]]
    spellings = {word:i for i,word in enumerate(words)}
    with TemporaryDirectory(dir=base) as tmp:
        source, result = Path(tmp)/"prompt.bin", Path(tmp)/"output.bin"
        with source.open("xb") as f:
            write(f, (*ids(prompt.encode(), spellings, sep),0))
        subprocess.run([run/"fabric","free",source,run/name,result], check=True)
        with result.open("rb") as f:
            reason, entry, units = free_response(f)
            if f.read(1):
                raise ValueError("Extra response")
    parts = [words[x] for x in units]
    suffix = (sep if prompt and parts else b"")+sep.join(parts)
    return dict(prompt=prompt, generated=suffix.decode(), status=reason, emitted_units=len(parts),
                cycle_entry=entry if reason=="cycle" else None)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("experiment",type=Path)
    parser.add_argument("--arm",choices=ARMS,default="feedback")
    parser.add_argument("--prompt",required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.experiment,args.arm,args.prompt),indent=2,ensure_ascii=False))
