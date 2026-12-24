"""Check all the local engineering files before replaying the published summaries."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import application
import streams


def boundaries(row):
    """Independently check the ordering of client and native measurements."""
    assert 0 < row["headers_ns"] <= row["http_ns"] <= row["complete_ns"]
    assert row["ticket_ns"] > 0 and row["status_ns"] > 0 and row["reused"]
    times = row["delta_ns"]
    if row["arm"] in ("shadow", "stream"):
        assert times == sorted(times) and times[-1] <= row["http_ns"]
        assert row["headers_ns"] <= times[0] <= row["first_text_ns"] <= row["http_ns"]
    else:
        assert not times and not row["events"] and row["first_text_ns"] == row["complete_ns"]
    if "trace" in row:
        t = row["trace"]
        stages = [t[k] for k in ("retrieve_ns", "read_ns", "compare_ns", "write_ns")]
        assert min(stages) >= 0 and sum(stages) <= t["native_ns"] <= row["complete_ns"]
        if times:
            assert 0 < t["first_ns"] <= t["native_ns"]
        else:
            assert t["first_ns"] == t["write_ns"] == 0


def delivery():
    """Supplement the locked score with raw clocks, phone files and draft pairs."""
    load = application.trial.load
    ledger = application.trial.HERE / "answers.jsonl"
    old = {(r["platform"], r["i"]): r for r in map(json.loads, ledger.read_bytes().splitlines())}
    reader = load(application.BASE / "reader/verified-orders.json")
    calls = Counter()
    for platform in ("phone", "host"):
        strict = {}
        for folder in (application.BASE / "paired", streams.ROOT):
            removed = load(folder / "phone/visit/cleanup.json")["removed"]
            for path in (folder / platform).glob("*.json"):
                row = load(path)
                assert path.stem == f'{row["i"]}-{row["arm"]}'
                if platform == "phone":
                    assert sha256(bytes.fromhex(row["snapshot"])).hexdigest() == removed[path.stem + ".v3"]
                if row["arm"] != "cli":
                    boundaries(row)
                if row["arm"] == "stream":
                    assert row["i"] not in strict
                    strict[row["i"]] = row
                calls[platform] += 1
        assert set(strict) == set(range(116))
        grades, changed, disagreement = [], [], []
        for i, r in sorted(strict.items()):
            reviewed = old[platform, i]
            assert bytes.fromhex(r["trace"]["draft"]).decode() == reviewed["draft"]
            assert r["trace"]["ids"] == reviewed["selections"]
            grades.append(reviewed["grade"])
            reply = r["reply"]
            v = reply["verification"]
            if i < 100:
                assert v == reviewed["check"] and reply["response"] == reviewed["delivered"]
            if sha256(bytes.fromhex(r["snapshot"])).hexdigest() != reviewed["snapshot"]:
                changed.append(i)
            direct = reader[i]["forward"]
            if (v["reason"], reply["response"]) != (direct["reason"], direct["text"]):
                disagreement.append(i)
        assert sum(grades[i:i+2] == ["C", "C"] for i in range(0, 100, 2)) == 15
        assert changed == [100, 101, 102, 103, 104, 105, 106, 107, 109, 113, 114, 115]
        assert disagreement == [112]
        assert grades[115] == "C" and strict[115]["reply"]["verification"]["reason"] == "missing"
    assert calls == {"host": 196, "phone": 180}
    print("PASS 376 calls and 180 handset session files")


def check():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    base = application.BASE
    digest, name = (HERE / "local.sha256").read_text().strip().split("  ")
    assert name == str((base / "SHA256SUMS").relative_to(application.trial.ROOT))
    application.inventory(base, base / "SHA256SUMS", digest)
    application.inventory(streams.ROOT, base / "panel.sha256",
                          "394ae590a1b15c9d3b2fb9761e63a7c6227c20eeb2b405f225c5909e3973342d")
    assert application.trial.sha(streams.ROOT / "freeze.json") == (
        "ff09d06fe05438004d6005c368ebf2ef696f7442f84ebf487196eb6c4f2651e6")
    for name, run in (("application", application.check), ("streams", streams.score)):
        data = run()
        actual = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
        assert actual == (HERE / (name + ".json")).read_bytes(), name
        print("PASS", name)
    delivery()
    for version in ("python3", "python3.12"):
        suites = application.trial.load(base / "final-tests" / (version + ".json"))
        assert len(suites) == 26 and sum(n for n, _ in suites.values()) == 366
        assert all(n and code == 0 for n, code in suites.values())
        for i, (count, _) in enumerate(suites.values()):
            log = (base / "final-tests" / f"{version}-{i:02}.log").read_text()
            assert re.search(rf"\bRan {count} tests? in ", log) and log.rstrip().endswith("OK")
        for panel in ("trees", "noise", "consistency"):
            path = base / "predictive" / f"{version}-{panel}.json"
            assert path.read_bytes() == (HERE / (panel + ".json")).read_bytes()
        partition = application.trial.load(base / "predictive" / f"{version}-partitions.log")
        assert partition["sha256"] == application.trial.load(HERE / "trees.json")["binary"]["oracle"]["sha256"]
        print("PASS", version, "research suites and comparisons")


if __name__ == "__main__":
    check()
