"""Check the standalone reader, retain the interrupted runs and verify the archive."""
from hashlib import file_digest
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import zipfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from generate import ARMS, generate_batch
from fit import digest, load, save, scoring
from observe import check, inputs
from record import read, responses
from stream import ROOT


def reverse(dataset, tape, doc, base, recorded):
    with TemporaryDirectory(dir=base) as tmp:
        _, prompts, _, _ = scoring.prepare(dataset, tape, Path(tmp), b" ")
        assert digest(Path(tmp)/"free.bin") == digest(recorded/"free.bin")
    questions = [q.decode() for q, _ in prompts.values()]
    checked = {}
    for arm in ARMS:
        answers = generate_batch(tape, doc, base, reversed(questions), arm, 1)
        rows = responses(recorded/f"{arm}-1.bin")
        for q, answer, seq in zip(questions, reversed(answers), rows, strict=True):
            assert answer["prompt"] == q and answer["status"] == "end"
            assert answer["used_mem"] == (seq[0][0] == 3)
            assert answer["emitted_units"] == len(seq)-1
            assert answer["generated"] == "".join(" "+s for _, _, s in seq[:-1])
        checked[arm] = dict(prompts=len(answers), used_mem=sum(a["used_mem"] for a in answers),
                            units=sum(a["emitted_units"] for a in answers))
    return dict(recordings=digest(recorded/"recordings.json"), reader=digest(HERE/"generate.py"),
                seed=1, reverse=checked)


def interrupted(first, confirmed):
    """Compare the original bytes through diagnosis and all later complete units."""
    with confirmed.open("rb") as f:
        prior = 0
        seq = []
        while f.peek(1)[0] != 4:
            _, _, s = read(f)
            if s is None:
                prior += 1
                seq.clear()
            else:
                seq.append(s)
        at = f.tell()
        tag, p, n = struct.unpack("<3I", f.read(12))
        assert tag == 4 and not n and 0 < p <= len(seq)
    with first.open("rb") as f:
        assert f.read(at) == confirmed.read_bytes()[:at]
        extra = 0
        while f.peek(1):
            start = f.tell()
            try:
                src, d, s = read(f)
            except struct.error:  # process stopped in the middle of a write
                f.seek(start)
                break
            assert src == 1 and d > 87 and s == seq[-p+extra % p]
            extra += 1
        return dict(file=digest(first), prompt=prior+1, period=p, matched_bytes=at,
                    later_complete_units=extra, trailing_bytes=len(f.read()))


def includes(old, new):
    if isinstance(old, dict):
        for k in old:
            includes(old[k], new[k])
    else:
        assert old == new


def original(base, data, result):
    # The obsolete entrypoint and the first report remain beside the raw
    # interruption files. Neither is used to create the current recordings.
    initial, certified = base/"eval", base/"validated"
    first = load(certified/"recordings.json")
    assert first["files"] == data["files"]
    assert all(digest(certified/k) == v for k, v in first["files"].items())
    assert load(initial/"inputs.json") == first["inputs"]["parent"]
    key = str((HERE/"record.py").relative_to(ROOT))
    assert digest(initial/"record.py") == first["inputs"]["parent"]["sources"][key]
    old = load(base/"report-v1.json")
    assert old["reader"] == digest(initial/"report.py")
    assert old["recordings"] == digest(certified/"recordings.json")
    assert old["replay"] == digest(base/"replay.json")
    for k in ("free", "forced", "observed", "split", "real", "training", "correction"):
        includes(old[k], result[k])
    for k in ("decisions", "forced", "training", "reader", "responses"):
        assert old["audit"][k] == result["audit"][k]
    failures = {}
    for path in sorted(initial.glob("*.bin")):
        if path.name in ("history-1.bin", "handoff-1.bin"):
            failures[path.name] = interrupted(path, certified/path.name)
        else:
            assert digest(path) == data["files"][path.name]
    assert len(failures) == 2
    return dict(interruptions=failures, matched_recordings=len(data["files"]),
                first_manifest=old["recordings"], first_results=digest(base/"report-v1.json"))


def preserve(dataset, tape, doc, rails, base, result_path, dest):
    recorded = base/"confirmed"
    data = check(base, recorded)
    assert data["inputs"] == inputs(tape, doc, rails, base)
    result = load(result_path)
    assert result["reader"] == digest(HERE/"report.py")
    assert result["novel_reader"] == digest(HERE/"novel.py")
    assert result["recordings"] == digest(recorded/"recordings.json")
    assert result["replay"] == digest(recorded/"replay.json")
    assert result["audit"]["reader"] == digest(HERE/"replay.py")
    audit = dict(reader=digest(Path(__file__)), results=digest(result_path))
    if (base/"validated").exists():
        audit["original"] = original(base, data, result)
    audit["standalone"] = reverse(dataset, tape, doc, base, recorded)
    if (base/"reverse.json").exists():
        assert load(base/"reverse.json") == audit["standalone"]
    parent = rails/"verified/wikitext2-rails.zip"
    if parent.is_file():
        audit["parent_zip"] = digest(parent)
        assert audit["parent_zip"] == parent.with_suffix(".zip.sha256").read_text().split()[0]
    print(audit, flush=True)
    dest.mkdir(parents=True, exist_ok=False)
    save(dest/"verification.json", audit)
    # The paired MEM, its recordings, dependencies and training tape
    # are stored in the separate rails archive.
    files = {p.resolve() for p in HERE.iterdir() if p.is_file()}
    files.update(p.resolve() for p in base.rglob("*") if p.is_file() and dest not in p.parents)
    files.update([result_path.resolve(), (dest/"verification.json").resolve()])
    path = dest/"wikitext2-probability.zip"
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for p in sorted(files):
            z.write(p, p.relative_to(ROOT))
    with zipfile.ZipFile(path) as z:
        assert len(z.namelist()) == len(set(z.namelist())) == len(files)
        for name in z.namelist():
            with z.open(name) as f:
                assert file_digest(f, "sha256").hexdigest() == digest(ROOT/name)
    sha = digest(path)
    with path.with_suffix(".zip.sha256").open("x") as f:
        print(sha, path.name, sep="  ", file=f)
    print("Verified", len(files), "entries", path.stat().st_size, sha)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 8:
        sys.exit("python -IB preserve.py DATASET TAPE DOCUMENT_ROOT RAILS BASE RESULTS NEW_ARCHIVE_DIR")
    preserve(*map(Path, sys.argv[1:]))
