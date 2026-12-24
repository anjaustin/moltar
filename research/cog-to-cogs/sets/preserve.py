"""Check standalone generation in reverse order and keep the complete local evidence."""
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate import generate
from verify import ARMS, SEEDS, Index, digest, load, parent, recordings, save, sequences, tape, topic
from record import responses
from stream import ROOT


def reverse(b, run):
    manifest = recordings(b, run)
    _, free = sequences(b)
    queries = [" ".join(prompt) for prompt, _, _ in free]
    checked = {}
    for arm in ("off", *ARMS):
        for mem in (False, True):
            label = arm+("-handoff" if mem else "")
            results = generate(b, run, reversed(queries), arm, mem, seed=1)
            original = responses(run/"eval"/f"{label}-1.bin")
            for q, answer, row in zip(queries, reversed(results), original, strict=True):
                assert answer["prompt"] == q and answer["status"] == "end"
                assert answer["used_mem"] == (row[0][0] == 3)
                assert answer["emitted_units"] == len(row)-1
                assert answer["generated"] == "".join(" "+w for _, _, w in row[:-1])
            checked[label] = dict(prompts=len(results), used_mem=sum(r["used_mem"] for r in results),
                                  emissions=sum(r["emitted_units"] for r in results))
    return dict(recordings=manifest, reader=digest(HERE/"generate.py"), seed=1, checks=checked)


def contributions(b, run):
    """Read the score before END and account for every vote by its first source."""
    ids = {s: i for i, s in enumerate(load(tape(b)/"vocab.json"))}
    db = Index(len(ids))
    db.restore(run/"sets.bin")
    prompts = list(topic.rows(parent(b)/"confirmed/free.bin"))
    results = {}
    for arm in ("growing", "growing-handoff"):
        for seed in SEEDS:
            name = f"{arm}-{seed}"
            trace = memoryview((run/"eval"/f"{name}.trace").read_bytes()).cast("I")
            counts = Counter()
            offset = 0
            for q, steps in zip(prompts, responses(run/"eval"/f"{name}.bin"), strict=True):
                offset += 11*len(steps)
                peak, r = trace[offset-11:offset-9]
                prompt = set(q)
                mem = {ids[s] for src, _, s in steps[:-1] if src == 3} - prompt
                private = {ids.get(s) for _, _, s in steps[:-1]} - prompt - mem
                a, m, g = (sum(db.weight(u) for u in db.rows[r] if u in keys)
                           for keys in (prompt, mem, private))
                assert a+m+g == peak
                counts.update(prompt=a, mem=m, private=g, private_more=g > a+m,
                              private_equal=g == a+m, private_less=g < a+m)
            assert offset == len(trace)
            results[name] = counts
    return results


def recover(b, run, archive, report, parents):
    """Regenerate the first handoff answer with only archived runtime files."""
    root, model = (p.resolve().relative_to(ROOT) for p in (b, run))
    ordered, doc = root/"wikitext2-probability", root/"wikitext2-document/run"
    runtime = {model/k for k in ("sets", "sets.bin", "sealed.json")}
    runtime.update(ordered/k for k in ("run/sealed.json", "one/sealed.json", "one/model.bin", "one/types.bin"))
    runtime.update({doc/"fabric", doc/"sealed.json", root/"wikitext2-consequences/tape/vocab.json"})
    runtime.update(doc/"document-class"/k for k in ("state.bin", "pooled.bin", "document.bin"))
    example = report["free"]["1"]["growing-handoff"]["first_prompt"]
    with TemporaryDirectory(dir=archive.parent) as tmp:
        for path in [*(b/k/"verified"/f"{k}.zip" for k in parents), archive]:
            with zipfile.ZipFile(path) as z:
                for name in z.namelist():
                    if Path(name) in runtime or (name.endswith(".py") and not name.startswith("build/")):
                        z.extract(name, tmp)
        for exe in (model/"sets", doc/"fabric"):
            (Path(tmp)/exe).chmod(0o700)
        saved = subprocess.check_output([sys.executable, "-IB", HERE.relative_to(ROOT)/"generate.py",
                                         root, model, "--prompt", example["prompt"], "--handoff"],
                                        cwd=tmp, text=True)
        actual = json.loads(saved)
        assert actual["status"] == "end" and actual["used_mem"]
        assert actual["generated"] == example["response"]
        print("Recovered first response from archives:", actual["emitted_units"], "units")


def preserve(b, run, result, dest):
    report = load(result)
    assert report["training"] == load(run/"sealed.json")
    assert report["manifests"] == load(run/"eval/recordings.json")
    assert report["training_replay"] == load(run/"training.json")
    assert report["inference_replay"] == load(run/"inference.json")
    assert all(digest(ROOT/name) == sha for name, sha in report["sources"].items())
    logic = run/"logic"
    wired = load(logic/"verification.json")
    assert wired["model"] == digest(run/"sealed.json")
    assert wired["recordings"] == digest(run/"eval/recordings.json")
    assert all(digest(ROOT/name) == sha for name, sha in wired["sources"].items())
    assert all(digest(logic/name) == sha for name, sha in wired["files"].items())
    for name in ("commits.bin", "sets.bin"):
        assert wired["files"][name] == report["training"]["files"][name]
    matched = {k: sha for k, sha in report["manifests"]["files"].items() if not k.startswith("off-")}
    assert len(matched) == wired["matched_inference_files"]
    assert all(digest(logic/name) == sha for name, sha in matched.items())
    parents = {}
    for name in ("wikitext2-rails", "wikitext2-probability"):
        path = b/name/"verified"/f"{name}.zip"
        parents[name] = digest(path)
        assert parents[name] == path.with_suffix(".zip.sha256").read_text().split()[0]
    checks = reverse(b, run)
    if (run/"reversed.json").exists():
        assert load(run/"reversed.json") == checks
    if (run/"collected.json").exists():
        assert digest(run/"collected.json") == digest(result)
    print("Standalone", checks, flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest/"verification.json", dict(standalone=checks, parents=parents, results=digest(result), wiring=wired,
                                       final_potential=contributions(b, run),
                                       reader=digest(Path(__file__))))
    files = {p.resolve() for directory in (HERE, HERE.parent/"coherence") for p in directory.iterdir()
             if p.is_file() and (p.suffix in (".md", ".cpp", ".h", ".py", ".json") or p.name == ".gitignore")}
    files.update((run/k).resolve() for k in (*report["training"]["files"], "sealed.json",
                                            "training.json", "inference.json"))
    files.update((run/"eval"/k).resolve() for k in (*report["manifests"]["files"], "recordings.json"))
    # The other outputs of this build matched the sealed bytes above.
    files.update((logic/k).resolve() for k in ("cells.h", "wired.cpp", "wired", "stats.json", "verification.json"))
    files.update([result.resolve(), (dest/"verification.json").resolve()])
    path = dest/"wikitext2-sets.zip"
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for p in sorted(files):
            archive.write(p, p.relative_to(ROOT))
    with zipfile.ZipFile(path) as archive:
        assert len(archive.namelist()) == len(set(archive.namelist())) == len(files)
        for name in archive.namelist():
            with archive.open(name) as f:
                assert file_digest(f, "sha256").hexdigest() == digest(ROOT/name)
    recover(b, run, path, report, parents)
    sha = digest(path)
    with path.with_suffix(".zip.sha256").open("x") as f:
        print(sha, path.name, sep="  ", file=f)
    print("Verified", len(files), "entries", path.stat().st_size, sha)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 5:
        sys.exit("python -IB preserve.py BUILD_ROOT RUN RESULTS NEW_ARCHIVE_DIR")
    preserve(*map(Path, sys.argv[1:]))
