"""Verify the focused regression from its recorded streams, without the collector."""
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
RAW = ROOT/"build/cog-to-cogs/coverage-limits"
sys.path.insert(0, str(HERE.parents[1]/"verification"))
from audit import read, turn
from pieces import prompt


def sha(data):
    return hashlib.sha256(data).hexdigest()


def check_text():
    table = (HERE/"pieces.tsv").read_bytes()
    assert sha(table) == "ed5c799af63165854fe68e7a806e6d008a5a2e5a282fa5c78aece62a494f5755"
    vocab = {}
    for line in table.decode().splitlines():
        token, end, data = line.split("\t")
        assert int(end) == (int(token) == 7)
        vocab[int(token)] = bytes.fromhex(data)
    cases = read(RAW/"freeze.json")["panel"]
    removed = read(RAW/"phone/visit-0/cleanup.json")["removed"]
    used = set()
    count = 0
    for platform in ("host", "phone"):
        for path in (RAW/platform).glob("*.json"):
            row = read(path)
            if platform == "phone":
                assert removed[path.stem+".v3"] == sha(bytes.fromhex(row["snapshot"]))
            if "trace" not in row:
                continue
            t = row["trace"]
            count += 1
            used.update(t["prompt"]+t["ids"])
            assert t["prompt"][0] == 1 and len(t["prompt"]) == row["reply"]["prompt_tokens"]
            assert t["ids"][-1] == 7 and 7 not in t["ids"][:-1]
            assert b"".join(vocab[x] for x in t["prompt"][1:]) == prompt(cases[row["i"]], row["reply"])
            assert b"".join(vocab[x] for x in t["ids"][:-1]).hex() == t["draft"]
    assert used == vocab.keys() and count == 40
    print(len(vocab), "pieces checked in", count, "prompts and drafts")


def compact():
    assert sha((RAW/"freeze.json").read_bytes()) == "2047957b7419d363ab0daf19b37e274a2a5bf03e1622997813850bb317a17501"
    assert sha((RAW/"indexes.json").read_bytes()) == "2f23a7409f50ae2b110484f160582eecdec6cafd07679294ba29b988eaa0307f"
    assert sha((RAW/"records.lock").read_bytes()) == "aa61aee5cce432f7be1e03d312e861c12bab569b7f18088c15e11f2b512fa578"
    assert read(RAW/"records.lock") == {str(p.relative_to(RAW)): sha(p.read_bytes()) for p in RAW.rglob("*.json")}
    check_text()
    removed = read(RAW/"phone/visit-0/cleanup.json")["removed"]
    for c in read(RAW/"freeze.json")["panel"]:
        i = c["i"]
        item = {"case": c}
        for system in ("host", "phone"):
            row = read(RAW/system/f"{i}-stream.json")
            reply = row["reply"]
            t = row["trace"]
            data = bytes.fromhex(row["snapshot"])
            assert turn(data) == [[c["question"], reply["response"]]]
            if system == "phone":
                assert removed[f"{i}-stream.v3"] == sha(data)
            assert row["events"] == [{"type": "delta", "text": reply["response"]}, {"type": "done", "result": reply}]
            item[system] = dict(draft=bytes.fromhex(t["draft"]).decode(), reply=reply, snapshot=sha(data),
                                ids=t["ids"], first=row["first_text_ns"], complete=row["complete_ns"],
                                native=t["native_ns"], writes=t["write_ns"])
        yield item


def check(items):
    assert len(items) == 16
    for i, row in enumerate(items):
        c = row["case"]
        assert c["i"] == i and c["expected"] != items[i ^ 1]["case"]["expected"]
        for key in ("snapshot", "ids", "draft", "reply"):
            assert row["host"][key] == row["phone"][key]
        for system in ("host", "phone"):
            r = row[system]
            assert r["ids"][-1] == 7 and 7 not in r["ids"][:-1]
            assert 0 < r["first"] <= r["complete"] and 0 <= r["writes"] <= r["native"] <= r["complete"]
            a = r["reply"]
            assert a["response"] == c["expected"] and a["finish_reason"] == "stop" and a["stored"]
            v = a["verification"]
            assert v["reason"] == c["reason"] and v["mode"] == "strict" and not v["history_ids"]
            assert v["passage_ids"] == ([] if i == 15 else a["passage_ids"])
            assert sorted(a["passage_ids"]) == list(range(len(c["docs"])))
            if c["reason"] == "supported":
                assert v["decision"] == ("keep" if r["draft"] == c["expected"] else "replace")
            else:
                assert v["decision"] == ("defer" if i == 15 else "qualify")
    for system in ("host", "phone"):
        rows = [x[system] for x in items]
        print(system, "16 results checked, stream medians in ns",
              {k: median(r[k] for r in rows) for k in ("first", "complete")},
              "residual", median(r["complete"]-r["native"]+r["writes"] for r in rows))


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["raw"], ["write"])
    path = HERE/"results.jsonl"
    if sys.argv[1:] == ["write"]:
        data = list(compact())
        check(data)
        with path.open("x") as f:
            for item in data:
                print(json.dumps(item, separators=(",", ":")), file=f)
    else:
        assert sha(path.read_bytes()) == "ed02d3fbd34d8c2be1ab676fca50bc0742b65ec8a6d924306105c9e85206d0b0"
        data = list(map(json.loads, path.read_bytes().splitlines()))
        if sys.argv[1:]:
            assert data == list(compact())
        check(data)
