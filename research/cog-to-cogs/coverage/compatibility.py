"""Separate release regression for trial 2, after the original host run.

Freeze the reference output, source, and build before running. For each
case, require the new default worker to reproduce the old server, and the
new one-shot strict server to reproduce the instrumented strict stream.
Compare complete parsed responses and V3 bytes. No grading or retries.
"""
from pathlib import Path
import shutil
import socket
import subprocess as sp
import sys

import trial

r = trial.r
RAW = r.ROOT/"build/cog-to-cogs/coverage"
OUT = RAW.parent/"coverage-compatibility"
REFERENCES = {"off": "old", "once": "stream"}


def inputs():
    cases = r.load(RAW/"freeze.json")["panel"]
    assert cases == trial.cases() and r.load(RAW/"freeze.json")["source"] == trial.sources()
    return dict(source=r.sha(Path(__file__)), build=r.sha(RAW/"freeze.json"),
                manifest=r.sha(RAW/"indexes.json"),
                references={f"{c['i']}-{arm}": r.sha(RAW/f"host/{c['i']}-{arm}.json")
                            for c in cases for arm in REFERENCES.values()})


def collect(lab):
    plan = r.load(RAW/"freeze.json")
    assert all(plan["build"][k] == v for k, v in r.identity(lab).items())
    assert r.index_files(RAW) == r.load(RAW/"indexes.json")["files"]
    OUT.mkdir()
    r.save(OUT/"freeze.json", dict(utc=r.now(), inputs=inputs()))
    work = lab/"compatibility"
    work.mkdir()
    shutil.copytree(RAW/"inputs", work/"inputs")
    assert r.index_files(work) == r.index_files(RAW)
    for case in plan["panel"]:
        for arm in REFERENCES:
            name = f"{case['i']}-{arm}"
            session = work/(name+".v3")
            if case["history"]:
                shutil.copyfile(work/f"inputs/{case['i']}/seed", session)
            opts = trial.options(case, arm, name)
            if arm == "once":
                opts.append("--rag-per-query")
            env = r.environment(lab)
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            with sp.Popen([lab/"bin/moltar-server", lab/r.GEN, *opts, "-p", str(port)],
                          cwd=work, env=env, stdout=sp.PIPE, stderr=sp.STDOUT) as server:
                try:
                    result = r.request(case, arm, server, port, port, env["MOLTAR_TOKEN"])
                finally:
                    server.terminate()
                    server.communicate(timeout=45)
            assert not server.returncode
            r.save(OUT/(name+".json"), dict(result, snapshot=session.read_bytes().hex()))
    assert r.index_files(work) == r.index_files(RAW)
    r.save(OUT/"records.lock", {f.name: r.sha(f) for f in OUT.glob("*.json")})


def check():
    assert r.load(OUT/"freeze.json")["inputs"] == inputs()
    assert r.load(OUT/"records.lock") == {f.name: r.sha(f) for f in OUT.glob("*.json")}
    for arm, ref in REFERENCES.items():
        differences = []
        for i in range(116):
            row = r.load(OUT/f"{i}-{arm}.json")
            expected = r.load(RAW/f"host/{i}-{ref}.json")
            assert row["reused"] and not row["events"] and row["ticket_ns"] > 0
            if any(row[k] != expected[k] for k in ("reply", "snapshot")):
                differences.append(i)
        print(arm, "matches", 116-len(differences), "differences", differences)
        assert not differences


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) <= 2
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]).resolve())
    check()
