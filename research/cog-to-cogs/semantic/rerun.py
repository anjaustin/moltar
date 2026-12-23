"""Rebuild the three readers and repeat their workloads using only DROP.

The reference hashes come from the sealed collections. A fresh run never
opens an old database, launches the model or contacts the phone.
"""
import json
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit

r, p, c, u = audit.r, audit.p, audit.c, audit.u
EXPECTED = (
    "701262211d52f220e515175c33d9e76420a000c2b1b7232b24f1b92ddf52c2a2",
    "30d6150374ba248c3c489695c4605ac54fc59cab1a9250796f48c0778a24c249",
    "c9f95680c77cf498114b6c2cd3418ba3de36392dde5591c4b22bd808aec2bbc2",
)


def digest(obj):
    return r.digest(r.encoded(obj))


def observation(record):
    """Retain revisions, writes, loaded facts, snapshot and every answer."""
    clean = audit.h.s.clean
    return digest({
        "before": record["start"]["revisions"],
        "after": record["end"]["revisions"],
        "writes": clean(record["writes"]),
        "loaded": record["loaded"],
        "digest": record["digest"],
        "size": record["size"],
        "replies": {k: clean(rows) for k, rows in record["replies"].items()},
    })


def reference(base, lock):
    """Calculate the expected result directly from all three archived builds."""
    assert r.sha(base/"records.lock") == lock
    for name, sha in r.load(base/"records.lock").items():
        assert r.sha(base/name) == sha, name
    frozen = r.load(base/"freeze.json")
    hashes = set()
    for device in ("host", "phone", "san"):
        folder = base/device
        sessions = [(name, request, observation(r.load(folder/(name+".json"))))
                    for *_, name, request in frozen["sessions"]]
        hashes.add(digest([frozen["structured"], r.sha(folder/"structured.txt"), sessions]))
    assert len(hashes) == 1
    return hashes.pop()


def later(train, records):
    """Recreate the recorded edits from positions, including repeated mentions."""
    rows = []
    for orig, edit in zip(records[::2], records[1::2]):
        key = orig["report"]
        doc = train[key]
        text = doc["passage"]
        assert r.digest(text) == orig["source"]
        qa = min((q for q in doc["qa_pairs"] if r.Q.fullmatch(q["question"].strip())),
                 key=lambda q: r.digest("question\0" + q["question"]))
        assert audit.v.direct(qa) == orig["op"]
        before, after = orig["events"], edit["events"]
        (i,) = [j for j, (x, y) in enumerate(zip(before, after)) if x != y]
        pos, old = before[i]
        new = after[i][1]
        assert 10 <= old <= 99 and 10 <= new <= 99 and pos == after[i][0]
        raw = bytearray(text.encode())
        positions = [pos]
        table = list(re.finditer(rb"\b(\d\d)(?:-yard| yd) FG\b", raw))
        if len(table) == len(before) and [int(m[1]) for m in table] == [n for _, n in before]:
            positions.append(table[i].start())
        for start in positions:
            assert raw[start:start+2] == str(old).encode()
            raw[start:start+2] = str(new).encode()
        assert r.digest(raw) == edit["source"]
        rows.append((key, qa, orig["op"], [(text, before), (raw.decode(), after)]))
    assert len(rows) == 100
    return rows


def workloads(path, records):
    old, _ = r.select(path)  # also checks the dataset digest
    with ZipFile(path) as z:
        train = json.loads(z.read("drop_dataset/drop_dataset_train.json"))
    second = later(train, records[200:400])
    third = later(train, records[400:])
    del train
    yield "semantic", p.signed(old), [("legacy", p.sessions(old))]
    yield "semantic2", c.explicit(second), [("legacy", p.sessions(old)), ("fresh", c.phases(second))]
    yield "semantic3", c.explicit(third), u.batches(old, second, third)


def invoke(tool, db, requests):
    wire = b"".join(map(r.encoded, requests))
    proc = sp.run([tool, db], input=wire, stdout=sp.PIPE, check=True)
    rows = [json.loads(line) for line in proc.stdout.splitlines()]
    assert all("error" not in row for row in rows)
    return rows


def phase(tool, db, writes, questions):
    start, *saved = invoke(tool, db, writes)
    assert len(saved) == len(writes)
    raw = db.read_bytes()
    queries = [q for group in questions.values() for q in group]
    inspect = [p.t.inspect(w["id"]) for w in writes]
    end, *frames = invoke(tool, db, queries + inspect)
    assert db.read_bytes() == raw
    assert len(frames) == 2*len(queries) + len(inspect)
    replies = {}
    it = iter(frames)
    for key, group in questions.items():
        replies[key] = []
        for _ in group:
            answer, meta = next(it), next(it)
            assert set(answer) == {"answer"} and "answer" not in meta
            replies[key].append({**answer, **meta})
    loaded = list(it)
    for obj, doc in zip(writes, loaded):
        assert doc["source"] == obj["text"]
        doc["source"] = r.digest(doc["source"])
    return observation(dict(start=start, end=end, writes=saved, replies=replies,
                            loaded=loaded, digest=r.digest(raw), size=len(raw)))


def run(folder, workload, expected):
    name, signed, batches = workload
    explicit = sp.check_output([folder/"structured"], input=signed)
    sessions = []
    revisions = queries = 0
    for db, phases in batches:
        for key, writes, questions in phases:
            result = phase(folder/name, folder/(name+"-"+db+".db"), writes, questions)
            sessions.append((key, digest([writes, questions]), result))
            revisions += len(writes)
            queries += sum(map(len, questions.values()))
    got = digest([r.digest(signed), r.digest(explicit), sessions])
    assert got == expected, (name, got, expected)
    print(name, len(sessions), "restarts,", revisions, "revisions,", queries,
          "answers,", len(explicit.splitlines())*7, "calculations matched")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Verification requires Python assertions")
    records, stats = audit.compact()
    assert len(EXPECTED) == len(stats["locks"]) == 3
    if sys.argv[1:] == ["reference"]:
        for base, lock, wanted in zip(audit.ROOTS, stats["locks"], EXPECTED):
            assert reference(base, lock) == wanted
            print(base.name, wanted)
    else:
        if len(sys.argv) not in (2, 3) or sys.argv[2:] not in ([], ["--san"]):
            sys.exit("usage: rerun.py DROP.zip [--san] | reference")
        flags = []
        if sys.argv[2:]:
            flags = ["CFLAGS=-O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined "
                     "-fno-sanitize-recover=all"]
        with TemporaryDirectory() as work:
            folder = Path(work)
            sp.run(["make", "-s", "-C", HERE, "-f", "Makefile", "-f", "revision.mk",
                    "-f", "checked.mk", f"OUT={folder}", *flags, "all", "revision", "checked",
                    folder/"structured"], check=True)
            runs = list(workloads(Path(sys.argv[1]), records))
            assert len(runs) == len(EXPECTED)
            for workload, expected in zip(runs, EXPECTED):
                run(folder, workload, expected)
