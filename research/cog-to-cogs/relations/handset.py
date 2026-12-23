"""Study 22. Reuse the isolated deployment and HTTP client from study 8."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import secrets
import shlex
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import splices
from splices import turns, p

HELPER = HERE.parents[2] / "build/cog-to-cogs/natural/device.py"
HELPER_SHA = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
LIBRARIES = ("libggml.so", "libggml-base.so", "libggml-cpu.so", "libllama.so", "libc++_shared.so")


def cases(root):
    rows = turns.replay(root)
    subset = [dict(i=x["i"], question=x["question"], docs=x["docs"]) for x in rows
              if x["kind"] == "ordinary" and x["bits"][1] in (0, 2) and x["bits"][2:] == [1, 0, 0, 0, 0]]
    assert len(subset) == 32
    return subset


def staged(lab, out):
    b = lab / "android/bin"
    return {**{s: b / s for s in LIBRARIES}, "cog-natural": b / "fixed", "splice": b / "splice",
            p.GEN: lab / p.GEN, "input.txt": out / "input.txt"}


def freeze(root, lab):
    out = root / "device"
    assert p.sha(HELPER) == HELPER_SHA
    assert turns.build(lab) == p.read(root / "freeze.json")["build"]
    blocks, payload, _ = splices.pairs(root)
    selected = cases(root)
    assert set(i for c in blocks[:6] for i in c["idx"]) <= {x["i"] for x in selected}
    out.mkdir()
    (out / "input.txt").write_bytes(b"".join(payload.splitlines(keepends=True)[:6]))
    files = [HERE / s for s in ("HANDSET.md", "handset.py", "fixed.c", "tools.mk", "splice.c", "splices.py")]
    src = turns.sources(files + [HERE.parent / "natural.c"])
    hashes = {n: p.sha(f) for n, f in staged(lab, out).items()}
    assert hashes[p.GEN] == p.MODEL
    p.save(out / "freeze.json", dict(utc=p.now(), helper=HELPER_SHA, cases=selected, staged=hashes,
                                     parent=p.sha(root / "review.lock"), source=src, edges=blocks[:6],
                                     ndk=(lab / "android-ndk-r27c/source.properties").read_text()))
    print("Frozen", p.sha(out / "freeze.json"))


def phone(lab, out, serial):
    # The old helper is needed only for live operation. Keep its historical
    # archive untouched, including the directory for cleanup receipts.
    assert p.sha(HELPER) == HELPER_SHA
    sys.path.insert(0, str(HELPER.parent))
    import device
    device.OUT = out

    class TestDevice(device.Device):
        case = None

        def script(self, cmd):
            spec = ""
            if self.case:
                for k, v in zip(("QUESTION", "FIRST", "SECOND"), [self.case["question"], *self.case["docs"]]):
                    spec += f"export REL_{k}={shlex.quote(v)}\n"
            return super().script(spec + cmd)

        def inventory(self):
            assert not self.remote(r"find . -mindepth 1 \( ! -user shell -o -type l \) -print")
            paths = sorted(x[2:] for x in self.remote("find . -type f -print").decode().splitlines()
                           if x != "./.owner")
            for path in paths:
                assert path in self.cfg["staged"] or re.fullmatch(
                    r"(server.pid|span[0-5].f32|(?:[0-9]|[12][0-9]|3[01])/(?:stream|json)(?:\.trace|\.v3(?:\.lock)?))",
                    path), path
            return {f: h for h, f in (x.split() for x in self.remote(
                "sha256sum " + " ".join(paths)).decode().splitlines())} if paths else {}

        def cleanup(self):
            self.case = None
            assert not self.remote('''for pid in $(pidof splice); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
            super().cleanup()

    d = TestDevice(lab)
    assert d.serial == serial
    return d


def collect(root, lab, serial):
    out = root / "device"
    meta = check(root)
    src = staged(lab, out)
    assert p.sha(HELPER) == meta["helper"] and all(p.sha(f) == meta["staged"][n] for n, f in src.items())
    d = phone(lab, out, serial)
    assert not d.owner.exists() and not (out / "setup.json").exists()
    before = d.snapshot()
    p.save(out / "setup.json", dict(freeze=p.sha(out / "freeze.json"), utc=p.now(), state=d.health_check()))
    secret = secrets.token_hex(24)
    directory = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before, serial=d.serial, dir=directory, secret=secret, staged=meta["staged"])
    p.save(d.owner, d.cfg)
    try:
        d.remote("mkdir " + " ".join(map(str, range(32))))
        for name, f in src.items():
            d.call("push", str(f), directory + "/" + name)
        d.remote("chmod 700 cog-natural splice")
        assert d.inventory() == meta["staged"]
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1] == b"6-7"
        target = "tcp:" + str(40000 + secrets.randbelow(20000))
        local = "tcp:" + d.call("forward", "tcp:0", target).decode().strip()
        d.cfg["link"] = [local, target]
        d.owner.write_text(json.dumps(d.cfg))
        assert d.cfg["link"] in d.links()
        options = f"{p.GEN} -t 2 -c 3072 --rag --rag-index private-index"
        for j, case in enumerate(meta["cases"]):
            d.case = case
            for stream in (bool(j % 2), not j % 2):
                state = d.health_check()
                row = d.http(case, j, options, stream)
                p.save(out / f"{j}-{'stream' if stream else 'json'}.json", dict(row, state=state))
        d.case = None
        for j in range(6):
            state = d.health_check()
            command = f"sed -n '{j+1}p' input.txt | taskset c0 ./splice {p.GEN} span{j}.f32"
            block = list(map(json.loads, d.remote(command).splitlines()))
            spans = d.remote(f"cat span{j}.f32")
            (out / f"span{j}.f32").write_bytes(spans)
            p.save(out / f"edge{j}.json", dict(state=state, block=block))
            splices.checked(block)
        actual = d.inventory()
        assert all(actual[n] == h for n, h in meta["staged"].items())
    finally:
        d.cleanup()


def check(root):
    out = root / "device"
    meta = p.read(out / "freeze.json")
    assert meta["helper"] == HELPER_SHA and meta["staged"][p.GEN] == p.MODEL
    assert meta["parent"] == p.sha(root / "review.lock") and meta["cases"] == cases(root)
    assert all(p.sha(HERE.parent / f) == h for f, h in meta["source"].items())
    assert meta["staged"]["input.txt"] == p.sha(out / "input.txt")
    assert (out / "input.txt").read_bytes() == b"".join((root / "splice/input.txt").read_bytes()
                                                      .splitlines(keepends=True)[:6])
    assert meta["edges"] == p.read(root / "splice/freeze.json")["cases"][:6]
    return meta


def replay(root, write=False):
    out = root / "device"
    meta = check(root)
    assert p.read(out / "setup.json")["freeze"] == p.sha(out / "freeze.json")
    receipt = p.read(out / "cleanup.json")
    assert receipt["absent"] and all(receipt["before"][k] == receipt["after"][k]
                                     for k in ("identity", "names", "links", "config"))
    assert all(receipt["removed"][n] == h for n, h in meta["staged"].items())
    posts, times = {}, []
    for j, case in enumerate(meta["cases"]):
        i = case["i"]
        a, b = [p.read(out / f"{j}-{route}.json") for route in ("json", "stream")]
        host = p.read(root / f"raw/{i}.json")[0]
        assert all(a[k] == b[k] for k in ("ids", "prompt", "prompt_hex", "stop", "draft_hex",
                                          "passages", "reply", "snapshot", "ends"))
        assert a["prompt"] == host["prompt"] and a["prompt_hex"] == host["prompt_hex"]
        assert a["reply"]["response"].encode().hex() == a["draft_hex"]
        assert b["events"][-1] == dict(type="done", result=a["reply"])
        assert "".join(x["text"] for x in b["events"][:-1]) == a["reply"]["response"]
        assert a["passages"] == a["reply"]["passage_ids"] == [1, 0]
        for route, x in (("json", a), ("stream", b)):
            assert x["i"] == i and x["reused"] and x["stop"] and x["ids"][-1] == 7
            assert x["reply"]["finish_reason"] == "stop" and x["reply"]["stored"] and x["turns"] == 1
            assert x["state"]["Thermal Status"] == "0" and x["state"]["BatteryLevelLow"] == "false"
            raw = bytes.fromhex(x["snapshot"])
            assert raw[172:] == case["question"].encode() + x["reply"]["response"].encode()
            assert receipt["removed"][f"{j}/{route}.v3"] == hashlib.sha256(raw).hexdigest()
            assert 0 < x["native_ns"] <= x["complete_ns"] and 0 < x["first_text_ns"] <= x["complete_ns"]
        posts[i] = a
        times.append(dict(i=i, first=b["first_text_ns"], stream=b["complete_ns"], json=a["complete_ns"],
                          outside_stream=b["complete_ns"]-b["native_ns"], outside_json=a["complete_ns"]-a["native_ns"],
                          differs=[k for k in ("ids", "draft_hex", "snapshot") if a[k] != host[k]]))
    raw = list(map(json.loads, (root / "splice/replies.jsonl").read_bytes().splitlines()))
    cubes = []
    for j, c in enumerate(meta["edges"]):
        block = p.read(out / f"edge{j}.json")["block"]
        cube = splices.checked(block)
        other = splices.checked(raw[len(splices.PLAN)*j:len(splices.PLAN)*(j+1)])
        span = out / f"span{j}.f32"
        assert p.sha(span) == receipt["removed"][span.name] and span.stat().st_size == splices.SPAN
        for x, idx in zip(block[:2], c["idx"]):
            assert x["ids"] == posts[idx]["ids"] and x["text"] == posts[idx]["draft_hex"]
        cubes.append(dict(task=c["task"], same_ids=sum(x["ids"] == y["ids"] for x, y in zip(cube, other)),
                          same_scores=sum((x["K"], x["M"]) == (y["K"], y["M"]) for x, y in zip(cube, other)),
                          median_ns=median(x["ns"] for x in cube),
                          **splices.measure([x["ids"] for x in cube])))
    result = dict(timings=times, cubes=cubes, median_ns={k: median(x[k] for x in times)
                  for k in ("first", "stream", "json", "outside_stream", "outside_json")})
    if write:
        p.save(out / "summary.json", result)
    assert result == p.read(out / "summary.json")
    print("PASS: 64 handset POSTs, 32 V3 pairs, six controlled interventions, cleanup receipt")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("freeze", "collect", "cleanup", "summarize", "replay"))
    ap.add_argument("root", type=Path)
    ap.add_argument("--lab", type=Path)
    ap.add_argument("--serial")
    args = ap.parse_args()
    root = args.root.resolve()
    if args.mode == "freeze":
        freeze(root, args.lab.resolve())
    elif args.mode == "collect":
        collect(root, args.lab.resolve(), args.serial)
    elif args.mode == "cleanup":
        phone(args.lab.resolve(), root / "device", args.serial).cleanup()
    else:
        replay(root, args.mode == "summarize")
