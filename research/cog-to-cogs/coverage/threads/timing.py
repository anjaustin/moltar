"""Phone-only thread control. Use the same tested handset lifecycle."""
import hashlib
import json
from pathlib import Path
import shutil
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"limits"))
import limits
from audit import turn
from pieces import prompt

r = limits.r
PREVIOUS = r.ROOT/"build/cog-to-cogs/coverage"
DETAIL = (0, 3, 18, 25)
options = r.options


def sources():
    paths = [HERE/"timing.py", HERE/"PROTOCOL.md", HERE.parent/"cases.jsonl",
             HERE.parent/"answers.jsonl", HERE.parent/"pieces.tsv",
             r.HERE/"audit.py", r.HERE/"pieces.py"]
    return {**limits.sources(), **{str(p.relative_to(r.ROOT)): r.sha(p) for p in paths}}


def plan():
    cases = list(map(json.loads, (HERE.parent/"cases.jsonl").read_bytes().splitlines()))[:32]
    rows = []
    for i, case in enumerate(cases):
        assert case["family"] == "cabin" and case["i"] == i
        order = [3, 2] if i in (0, 18) else [2, 3] if i in DETAIL else [2]
        for n in order:
            rows.append(dict(case, i=len(rows), original=i, threads=n, extra=False))
        if i in DETAIL:
            rows.append(dict(case, i=len(rows), original=i, threads=2, extra=True))
    return rows


def arms(i, mobile):
    assert mobile
    return ["shadow", "json"] if plan()[i]["extra"] else ["stream"]


def command(case, arm, name):
    args = options(case, arm, name)
    args[:4] = ["-t", str(case["threads"]), "-c", "2048"]
    return args


def prepare(lab, out):
    assert r.sha(PREVIOUS/"review.lock") == "4993799e7d6fe83cc5edb14d68c2bcb3204fb61acb0c89f38cd238f251569beb"
    assert r.sha(PREVIOUS/"indexes.json") == "04eb7ed221d421b699b14e4f8f66cf01aa5538b133347ab61e95183c3410c297"
    old = r.load(PREVIOUS/"indexes.json")["files"]
    assert r.index_files(PREVIOUS) == old
    prior = PREVIOUS.parent/"coverage-limits/freeze.json"
    assert r.sha(prior) == "2047957b7419d363ab0daf19b37e274a2a5bf03e1622997813850bb317a17501"
    assert r.identity(lab) == r.load(prior)["build"]
    r.freeze(lab, out)
    hashes = r.load(PREVIOUS/"review.lock")["hashes"]
    ids = []
    for i in range(32):
        name = f"phone/{i}-stream.json"
        assert r.sha(PREVIOUS/name) == hashes[name]
        ids.append(r.load(PREVIOUS/name)["trace"]["prompt"])
    r.save(out/"prompts.json", ids)
    assert r.sha(out/"prompts.json") == "fc9a5f01748963b9e9abc1b77787110f9200520f30ce18cafb78a415e380cd53"
    expected = {}
    for c in plan():
        a, b = f"inputs/{c['original']}/", f"inputs/{c['i']}/"
        shutil.copytree(PREVIOUS/a, out/b)
        expected.update({b+k[len(a):]: v for k, v in old.items() if k.startswith(a)})
    assert r.index_files(out) == expected
    r.save(out/"indexes.json", dict(utc=r.now(), freeze=r.sha(out/"freeze.json"), files=expected))
    print("freeze", r.sha(out/"freeze.json"), "index manifest", r.sha(out/"indexes.json"))


def times(row):
    t = row["trace"]
    return dict(first=row["first_text_ns"], complete=row["complete_ns"], native=t["native_ns"],
                retrieve=t["retrieve_ns"], residual=row["complete_ns"]-t["native_ns"]+t["write_ns"])


def compare(a, b):
    for key in ("first", "complete", "native", "retrieve", "residual"):
        diff = [times(x)[key]-times(y)[key] for x, y in zip(a, b)]
        print(key, diff, "median", median(diff))


def check(out):
    assert r.sha(out/"prompts.json") == "fc9a5f01748963b9e9abc1b77787110f9200520f30ce18cafb78a415e380cd53"
    prompts = r.load(out/"prompts.json")
    freeze, manifest = r.load(out/"freeze.json"), r.load(out/"indexes.json")
    assert freeze["source"] == sources() and freeze["panel"] == plan()
    assert manifest["freeze"] == r.sha(out/"freeze.json") and manifest["files"] == r.index_files(out)
    assert all(freeze["build"][k] == v for k, v in r.MODELS.items())
    visit, = (out/"phone").glob("visit-*")
    setup, cleanup = r.load(visit/"setup.json"), r.load(visit/"cleanup.json")
    assert setup["freeze"] == manifest["freeze"] and cleanup["absent"] and not (visit/"owner.json").exists()
    assert cleanup["before"]["identity"] == ["2000", "devonn", "34"]
    for k in ("names", "config", "identity", "links"):
        assert cleanup["before"][k] == cleanup["after"][k]
    staged = dict(manifest["files"])
    for k, h in freeze["build"].items():
        if k.startswith("android/bin/") or k in r.MODELS:
            staged[Path(k).name] = h
    assert setup["staged"] == staged and all(cleanup["removed"][k] == h for k, h in staged.items())
    print("staged and removed", len(staged), len(cleanup["removed"]))
    old = list(map(json.loads, (HERE.parent/"answers.jsonl").read_bytes().splitlines()))
    vocab = {}
    for line in (HERE.parent/"pieces.tsv").read_text().splitlines():
        token, end, data = line.split("\t")
        assert int(end) == (int(token) == 7)
        vocab[int(token)] = bytes.fromhex(data)
    samples = {}
    differences = []
    for c in plan():
        i, j = c["i"], c["original"]
        target = old[j]["phone"]
        assert turn((out/f"inputs/{i}/seed").read_bytes()) == c["history"]
        for k, text in enumerate(c["docs"]):
            assert (out/f"inputs/{i}/index/chunk_{k}.txt").read_text() == text
        for arm in arms(i, True):
            name = f"{i}-{arm}"
            row = r.load(out/f"phone/{name}.json")
            assert row["state"]["Thermal Status"] == "0" and row["state"]["BatteryLevelLow"] == "false"
            assert row["arm"] == arm and row["i"] == i and row["reused"] and row["ticket_ns"] > 0
            a, t = row["reply"], row["trace"]
            data = bytes.fromhex(row["snapshot"])
            assert cleanup["removed"][name+".v3"] == hashlib.sha256(data).hexdigest()
            assert turn(data) == c["history"]+[[c["question"], a["response"]]]
            assert a["stored"] and a["finish_reason"] == "stop"
            assert t["ids"][-1] == 7 and 7 not in t["ids"][:-1] and t["prompt"][0] == 1
            assert t["prompt"] == prompts[j]
            assert b"".join(vocab[x] for x in t["prompt"][1:]) == prompt(c, target["reply"])
            assert 0 < row["first_text_ns"] <= row["complete_ns"] and 0 < t["native_ns"] <= row["complete_ns"]
            if arm == "stream":
                assert row["events"] == [dict(type="delta", text=a["response"]), dict(type="done", result=a)]
            if arm == "json":
                assert not row["events"] and not t["write_ns"] and not t["first_ns"]
            if arm == "shadow":
                assert "".join(e["text"] for e in row["events"][:-1]) == a["response"]
                assert row["events"][-1] == dict(type="done", result=a)
                expected = dict(target["reply"], response=target["draft"],
                                verification=dict(target["reply"]["verification"], mode="shadow"))
            else:
                expected = target["reply"]
                if cleanup["removed"][name+".v3"] != target["snapshot"]:
                    differences.append((name, "snapshot"))
            if a != expected:
                differences.append((name, "reply"))
            if t["ids"] != target["ids"] or bytes.fromhex(t["draft"]).decode() != target["draft"]:
                differences.append((name, "generation"))
            samples[j, c["threads"], arm] = row
    assert len(samples) == len(list((out/"phone").glob("*.json"))) == 44
    two = [samples[i, 2, "stream"] for i in range(32)]
    detail = [two[i] for i in DETAIL]
    three = [samples[i, 3, "stream"] for i in DETAIL]
    shadow = [samples[i, 2, "shadow"] for i in DETAIL]
    for (i, n, arm), x in samples.items():
        assert x["trace"]["prompt"] == two[i]["trace"]["prompt"]
    print("differences", differences)
    for group in (two, detail, three, shadow, [samples[i, 2, "json"] for i in DETAIL]):
        print(len(group), "medians ns", {k: median(times(x)[k] for x in group) for k in times(group[0])
                                        if k != "first" or group[0]["arm"] != "json"})
    print("strict two minus three, ns")
    compare(detail, three)
    print("two threads, strict minus shadow, ns")
    compare(detail, shadow)
    assert not differences


if __name__ == "__main__":
    assert __debug__
    action, path, *args = sys.argv[1:]
    out = Path(path).resolve()
    r.panel, r.source, r.arms, r.options = plan, sources, arms, command
    if action == "prepare":
        prepare(Path(args[0]).resolve(), out)
    elif action == "phone":
        limits.phone.collect(Path(args[0]).resolve(), out, args[1])
    else:
        assert action in ("seal", "check")
        hashes = {str(p.relative_to(out)): r.sha(p) for p in out.rglob("*.json")}
        if action == "seal":
            r.save(out/"records.lock", hashes)
        assert r.load(out/"records.lock") == hashes
        check(out)
