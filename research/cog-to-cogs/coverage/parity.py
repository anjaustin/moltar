"""Regression only: compare the second host build to all trial 1 strict deliveries.

Freeze this comparison, previous inputs and measurements and the next build
before any invocation. Each case is a fresh release CLI process. Require
exact final stdout, decision, evidence IDs and V3 bytes. Record every
difference. Never retry a recorded case. Does not contribute to panel scores.
"""
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

from trial import r, sources

HERE = Path(__file__).resolve()
OLD = r.ROOT/"build/cog-to-cogs/verification"
NEW = OLD.parent/"coverage"
OUT = OLD.parent/"coverage-parity"


def collect(lab):
    build = r.load(NEW/"freeze.json")
    assert build["source"] == sources()
    assert all(build["build"][k] == v for k, v in r.identity(lab).items())
    assert r.sha(OLD/"review.lock") == "00ea8e0fcfddc1132deebed1741c8ca8ec3dc2918d29d3a600683058a8fb53ce"
    before = r.load(OLD/"review.lock")["hashes"]
    assert before == {str(f.relative_to(OLD)): r.sha(f) for f in OLD.rglob("*.json")}
    assert r.index_files(OLD) == r.load(OLD/"indexes.json")["files"]
    cases, expected = [], []
    for c in r.load(OLD/"freeze.json")["panel"]:
        s = r.load(OLD/f"host/{c['i']}-stream.json")
        expected.append(dict(stdout=s["reply"]["response"]+"\n", verification=s["reply"]["verification"],
                             session=s["snapshot"]))
        cases.append(c["question"])
    OUT.mkdir()
    r.save(OUT/"freeze.json", dict(utc=r.now(), source=r.sha(HERE), build=r.sha(NEW/"freeze.json"),
                                  previous=r.sha(OLD/"review.lock"), questions=cases, expected=expected))
    work = lab/"parity"
    work.mkdir()
    shutil.copytree(OLD/"inputs", work/"inputs")
    assert r.index_files(work) == r.index_files(OLD)
    for c in r.load(OLD/"freeze.json")["panel"]:
        name = str(c["i"])
        session = work/(name+".v3")
        if c["history"]:
            shutil.copyfile(work/"inputs"/name/"seed", session)
        args = [lab/"bin/moltar-agent", lab/r.GEN, *r.options(c, "cli", name), "--prompt", c["question"]]
        p = sp.run(args, env=r.environment(lab), cwd=work, capture_output=True, check=True, timeout=240)
        v = json.loads(p.stderr.split(b"[moltar] verification=")[1].splitlines()[0])
        r.save(OUT/(name+".json"), dict(stdout=p.stdout.decode(), verification=v, session=session.read_bytes().hex()))
    assert r.index_files(work) == r.index_files(OLD)
    r.save(OUT/"records.lock", {p.name: r.sha(p) for p in OUT.glob("*.json")})


def check():
    plan = r.load(OUT/"freeze.json")
    assert plan["source"] == r.sha(HERE) and plan["build"] == r.sha(NEW/"freeze.json")
    assert r.load(OUT/"records.lock") == {p.name: r.sha(p) for p in OUT.glob("*.json")}
    assert len(plan["questions"]) == len(plan["expected"]) == 116
    mismatches = []
    for i, want in enumerate(plan["expected"]):
        row = r.load(OUT/f"{i}.json")
        if want != row:
            mismatches.append((i, [k for k in want if want[k] != row.get(k)]))
    print("Release CLI, trial 1 response, verification and V3 matches:", 116-len(mismatches), "differences:", mismatches)
    assert not mismatches


if __name__ == "__main__":
    assert __debug__
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]).resolve())
    check()
