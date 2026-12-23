"""Supplement: replay the previous kiln failure with the exact saved history.

Before inference lock the input bytes, trial build and this program. Run every
question once each in shadow and strict mode, on the original six documents
and on just the five previously ranked. Retain the original generation
settings and restored session. Expect equal ranked inputs, drafts and IDs.
Require 16 exact strict answers on five and 16 explicit refusals on six.
Count correct answers lost on six separately. Stop on operational failure.
"""
import json
from pathlib import Path
import re
import subprocess as sp
import sys

from audit import RAW, ROOT, digest, read, turn
import run as r

OUT = RAW.parent/"verification-cabins"
OLD = RAW.parent/"natural"
SCRIPT = Path(__file__).resolve()


def collect(lab):
    meta = read(RAW/"freeze.json")
    assert r.identity(lab) == meta["build"] and r.source() == meta["source"]
    initial = read(OLD/"additional/memory.json")
    history = read(OLD/"history/stock.json")["snapshot"]
    assert [q for q, _ in turn(bytes.fromhex(history))] == initial["facts"]
    assert len(initial["rows"]) == 16 and len(initial["documents"]) == 6
    assert all(x["off"]["chunks"] == list(range(5)) for x in initial["rows"])
    OUT.mkdir()
    r.save(OUT/"freeze.json", dict(initial=initial, history=history, utc=r.now(), build=r.sha(RAW/"freeze.json"),
                                   program=r.sha(SCRIPT), audit=r.sha(SCRIPT.with_name("audit.py"))))
    env = r.environment(lab)
    assert (lab/"bin"/r.ENC).samefile(lab/r.ENC)
    root = lab/"cabins"
    root.mkdir()
    for n in (5, 6):
        index = root/str(n)
        for j, doc in enumerate(initial["documents"][:n]):
            text = root/"source.txt"
            text.write_text(doc)
            sp.run([lab/"bin/moltar_rag_native", "ingest", text, index, "native", lab/r.ENC],
                   check=True, capture_output=True, env=env, timeout=180)
            assert (index/f"chunk_{j}.txt").read_text().strip() == doc
        assert int((index/"manifest.txt").read_text()) == n
        for i, x in enumerate(initial["rows"]):
            for mode in ("shadow", "strict"):
                name = f"{n}-{i}-{mode}"
                session = root/(name+".v3")
                session.write_bytes(bytes.fromhex(history))
                args = [lab/"bin/moltar-agent", lab/r.GEN, "-t", "3", "-c", "2048", "--session", session,
                        "--rag-index", index, "--verify", mode]
                p = sp.run(args, env=env, input=(x["question"]+"\nquit\n").encode(),
                           capture_output=True, check=True, timeout=240)
                logs = [s for s in p.stderr.decode(errors="replace").splitlines() if s.startswith("[moltar] ")]
                v = next(json.loads(s.split("verification=", 1)[1]) for s in logs if "verification=" in s)
                status = next(s for s in logs if "generated, stop)" in s)
                r.save(OUT/(name+".json"), dict(verification=v, status=status, stdout=p.stdout.decode(),
                                               snapshot=session.read_bytes().hex()))
    r.save(OUT/"record.lock", {f.name: r.sha(f) for f in OUT.glob("*.json")})


def check():
    assert read(OUT/"record.lock") == {f.name: r.sha(f) for f in OUT.glob("*.json")}
    lock = read(OUT/"freeze.json")
    assert lock["program"] == r.sha(SCRIPT) and lock["build"] == r.sha(RAW/"freeze.json")
    assert lock["audit"] == r.sha(SCRIPT.with_name("audit.py"))
    prior = turn(bytes.fromhex(lock["history"]))
    wrong = []
    for i, x in enumerate(lock["initial"]["rows"]):
        status = set()
        for n in (5, 6):
            for mode in ("shadow", "strict"):
                row = read(OUT/f"{n}-{i}-{mode}.json")
                saved = turn(bytes.fromhex(row["snapshot"]))
                answer = row["stdout"].split("Moltar: ", 1)[1].rsplit("\n\nYou: ", 1)[0]
                assert saved == prior+[[x["question"], answer]]
                assert re.search(fr"generated, stop\); passages=5; history={i}; chunks=0,1,2,3,4$", row["status"])
                status.add(row["status"])
                v = row["verification"]
                assert v["mode"] == mode and v["passage_ids"] == []
                if n == 5:
                    assert v["reason"] == "supported" and v["history_ids"] == [i]
                else:
                    assert v["decision"] == "defer" and v["reason"] == "incomplete" and not v["history_ids"]
                if mode == "strict":
                    assert answer == (x["target"] if n == 5 else "I can't verify this answer with only part of the evidence.")
                else:
                    assert answer == x["off"]["response"]
        assert len(status) == 1
        if not re.search(r"\b"+x["target"]+r"\b", x["off"]["response"], re.I):
            wrong.append((i, x["off"]["response"]))
    print("Six documents: 16 refusals. Five: 16 exact. Original target absent:", wrong)


if __name__ == "__main__":
    assert __debug__
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]).resolve())
    check()
