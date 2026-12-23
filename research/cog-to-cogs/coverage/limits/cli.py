"""Regression after the partial-count fix, outside both scored panels.

Run the final release host CLI once on each original index and V3 seed.
Require exact stdout, decision object and session bytes; no retries.
Freeze these references and the executable before the first generation.
"""
import json
from pathlib import Path
import shutil
import subprocess as sp
import sys

import limits

r = limits.r
ROOT = r.ROOT/"build/cog-to-cogs"
OUT = ROOT/"limits-cli"


def collect(lab):
    fixed = r.load(ROOT/"coverage-limits/freeze.json")
    assert fixed["source"] == limits.sources()
    assert all(fixed["build"][k] == h for k, h in r.identity(lab).items())
    work = lab/"cli-replay"
    work.mkdir()
    expected = {}
    jobs = []
    for panel in ("verification", "coverage"):
        previous = ROOT/panel
        cwd = work/panel
        shutil.copytree(previous/"inputs", cwd/"inputs")
        assert r.index_files(cwd) == r.load(previous/"indexes.json")["files"]
        for c in r.load(previous/"freeze.json")["panel"]:
            i = c["i"]
            name = f"{panel}-{i}"
            src = r.load(previous/f"host/{i}-stream.json")
            args = r.options(c, "cli", name)
            if panel == "coverage" and i < 32:
                args[:4] = ["-t", "3", "-c", "2048"]
            opts = [*args, "--prompt", c["question"]]
            expected[name] = dict(stdout=src["reply"]["response"]+"\n", verification=src["reply"]["verification"],
                                  snapshot=src["snapshot"])
            if c["history"]:
                shutil.copyfile(cwd/f"inputs/{i}/seed", cwd/(name+".v3"))
            jobs.append((name, panel, opts))
    OUT.mkdir()
    r.save(OUT/"freeze.json", dict(utc=r.now(), source=r.sha(Path(__file__)),
                                  build=r.sha(ROOT/"coverage-limits/freeze.json"), jobs=jobs, expected=expected,
                                  manifests={p: r.sha(ROOT/p/"indexes.json") for p in ("verification", "coverage")}))
    for name, panel, opts in jobs:
        cwd = work/panel
        result = sp.run([lab/"bin/moltar-agent", lab/r.GEN, *opts], capture_output=True,
                        cwd=cwd, env=r.environment(lab), timeout=240, check=True)
        _, raw = result.stderr.split(b"[moltar] verification=")
        r.save(OUT/(name+".json"), dict(stdout=result.stdout.decode(),
                                        verification=json.loads(raw.splitlines()[0]),
                                        snapshot=(cwd/(name+".v3")).read_bytes().hex()))
    for panel in ("verification", "coverage"):
        assert r.index_files(work/panel) == r.load(ROOT/panel/"indexes.json")["files"]
    r.save(OUT/"records.lock", {p.name: r.sha(p) for p in OUT.glob("*.json")})


def check():
    plan = r.load(OUT/"freeze.json")
    assert plan["source"] == r.sha(Path(__file__)) and plan["build"] == r.sha(ROOT/"coverage-limits/freeze.json")
    assert r.load(OUT/"records.lock") == {p.name: r.sha(p) for p in OUT.glob("*.json")}
    assert set(plan["expected"]) == {f"{s}-{i}" for s in ("verification", "coverage") for i in range(116)}
    failures = [k for k, v in plan["expected"].items() if r.load(OUT/(k+".json")) != v]
    print(len(plan["expected"])-len(failures), "matches, differences", failures)
    assert not failures


if __name__ == "__main__":
    assert __debug__ and len(sys.argv) <= 2
    if len(sys.argv) == 2:
        collect(Path(sys.argv[1]).resolve())
    check()
