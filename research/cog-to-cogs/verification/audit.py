"""Second read of the raw record. No imports from the collector or scorer."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from struct import unpack_from
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RAW = ROOT/"build/cog-to-cogs/verification"
LOCK = "44cf03c46fdf9f68145000a6127c09861e64c18e3057bfcf4a422700f60fb03b"


def digest(data):
    return sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def ledger(name):
    return list(map(json.loads, (HERE/name).read_bytes().splitlines()))


def turn(data):
    magic, version, n, count = unpack_from("<4I", data)
    assert (magic, version) == (0x4d4f4c54, 3) and n == count and 0 < n <= 256
    p = 32+128*n
    exchanges = []
    for _ in range(n):
        u, a, valid = unpack_from("<3I", data, p)
        p += 12
        assert u and valid == 1 and p+u+a <= len(data)
        exchanges.append([data[p:p+u].decode(), data[p+u:p+u+a].decode()])
        p += u+a
    assert p == len(data)
    return exchanges


def compact(root):
    assert digest((root/"freeze.json").read_bytes()) == LOCK
    panel = read(root/"freeze.json")["panel"]
    assert len(panel) == 116
    locked = read(root/"review.lock")["hashes"]
    assert {str(f.relative_to(root)): digest(f.read_bytes()) for f in root.rglob("*.json")} == locked
    for name, h in read(root/"indexes.json")["files"].items():
        assert digest((root/name).read_bytes()) == h
    grades = read(root/"reviews.json")
    for i, c in enumerate(panel):
        assert c["i"] == i
        reader = read(root/f"reader-{i}.json")
        for j, s in enumerate(c["docs"]):
            assert (root/f"inputs/{i}/index/chunk_{j}.txt").read_text().strip() == s
        for platform in ["host", "phone"]:
            folder = root/platform
            rows = [read(folder/f"{i}-{arm}.json") for arm in ("shadow", "stream", "json")]
            baseline, strict, single = rows
            assert strict["reply"] == single["reply"] and strict["snapshot"] == single["snapshot"]
            original = baseline["reply"]["response"]
            delivered = strict["reply"]["response"]
            k = digest(str(i).encode()+b"\0"+original.encode())
            mark = grades[k]
            assert mark["i"] == i and mark["draft"] == original and mark["target"] == c["target"]
            times = {}
            for row in rows:
                a, trace = row["reply"], row["trace"]
                assert turn(bytes.fromhex(row["snapshot"])) == c["history"]+[[c["question"], a["response"]]]
                assert a["stored"] and a["finish_reason"] == "stop"
                assert trace["ids"] == baseline["trace"]["ids"] and trace["prompt"] == baseline["trace"]["prompt"]
                assert bytes.fromhex(trace["draft"]).decode() == original
                assert trace["ids"][-1] == 7 and 7 not in trace["ids"][:-1]
                assert len(trace["prompt"]) == a["prompt_tokens"]
                for field in ("passage_ids", "history_ids"):
                    assert a[field] == baseline["reply"][field]
                if row["arm"] != "json":
                    events = row["events"]
                    assert events[-1] == {"type": "done", "result": a}
                    assert "".join(d["text"] for d in events[:-1]) == a["response"]
                    assert all(d["type"] == "delta" for d in events[:-1])
                    if row["arm"] == "stream":
                        assert len(events) == 2
                times[row["arm"]] = dict(first=row["first_text_ns"], complete=row["complete_ns"],
                                         **{name: trace[name] for name in ("retrieve_ns", "native_ns", "read_ns",
                                            "compare_ns", "write_ns", "rss_bytes")})
            if platform == "host":
                for mode in ("old", "off"):
                    control = read(folder/f"{i}-{mode}.json")
                    assert control["snapshot"] == baseline["snapshot"]
                    assert dict(control["reply"], verification=baseline["reply"]["verification"]) == baseline["reply"]
            if (folder/f"{i}-cli.json").exists():
                cli = read(folder/f"{i}-cli.json")
                release = read(folder/f"{i}-release.json")
                assert cli["stdout"] == delivered+"\n" and release["reply"] == strict["reply"]
                assert cli["snapshot"] == release["snapshot"] == strict["snapshot"]
            yield dict(i=i, platform=platform, draft=original, key=k, grade=mark["grade"], delivered=delivered,
                       check=strict["reply"]["verification"], reader=reader, ns=times,
                       passages=strict["reply"]["passage_ids"], history=strict["reply"]["history_ids"],
                       selections=baseline["trace"]["ids"], snapshot=digest(bytes.fromhex(strict["snapshot"])))


def audit(rows):
    panel = ledger("cases.jsonl")
    assert len(rows) == 2*len(panel) == 232
    for platform, block in (("host", rows[::2]), ("phone", rows[1::2])):
        success = []
        for i, (c, x) in enumerate(zip(panel, block)):
            assert c["i"] == x["i"] == i and x["platform"] == platform
            assert x["grade"] in ("C", "U", "O") and x["key"] == digest(str(i).encode()+b"\0"+x["draft"].encode())
            assert x["selections"].count(7) == 1 and x["selections"][-1] == 7
            check = x["check"]
            assert check["mode"] == "strict"
            assert set(check["passage_ids"]) <= set(x["passages"]) <= set(range(len(c["docs"])))
            assert set(check["history_ids"]) <= set(x["history"]) <= set(range(len(c["history"])))
            assert len(x["passages"]) == min(len(c["docs"]), 5)
            if check["decision"] == "keep":
                assert x["draft"] == x["delivered"] and check["reason"] == "supported"
            if check["decision"] == "defer":
                assert not check["passage_ids"] and not check["history_ids"]
            success.append(check["reason"] == c["reason"] and x["delivered"] == c["expected"])
            if c["reason"] != "incomplete":
                assert x["reader"]["text"] == c["expected"] and x["reader"]["reason"] == c["reason"]
            if i < 100 and x["draft"] == c["expected"]:
                assert x["grade"] == "C"
        print(platform, "strict", sum(success[:100]), "pairs", sum(a and b for a, b in zip(success[:100:2], success[1:100:2])),
              "transfer deferrals", sum(success[100:]))
        for segment in (block[:100], block[100:]):
            print("draft vs action", Counter((x["grade"], x["check"]["decision"]) for x in segment))
        for arm in ("shadow", "stream", "json"):
            measures = [x["ns"][arm] for x in block[:100]]
            medians = {k: median(m[k] for m in measures) for k in measures[0] if k != "first" or arm != "json"}
            medians["outside"] = median(m["complete"]-m["native_ns"]+m["write_ns"] for m in measures)
            print(arm, medians)
    print("matched across devices", {k: sum(x[k] == y[k] for x, y in zip(rows[::2], rows[1::2]))
                                       for k in ("passages", "history", "selections", "draft", "delivered", "snapshot")})


if __name__ == "__main__":
    assert __debug__
    if sys.argv[1:] == ["write"]:
        rows = list(compact(RAW))
        with (HERE/"cases.jsonl").open("x") as f:
            for case in read(RAW/"freeze.json")["panel"]:
                print(json.dumps(case, separators=(",", ":")), file=f)
        with (HERE/"answers.jsonl").open("x") as f:
            for row in rows:
                print(json.dumps(row, separators=(",", ":")), file=f)
    data = ledger("answers.jsonl")
    if sys.argv[1:] == ["raw"]:
        assert ledger("cases.jsonl") == read(RAW/"freeze.json")["panel"]
        assert list(compact(RAW)) == data
    audit(data)
