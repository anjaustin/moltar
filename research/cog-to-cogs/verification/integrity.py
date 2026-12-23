"""Independent accounting for the original verification trial and its replay."""
from collections import Counter
from statistics import median
import sys

from audit import HERE, RAW, digest, ledger, read, turn

HASHES = {
    "cases.jsonl": "fc482103b74022734f1c563a46f552e9e61081e287441d4e2da7cbe277131435",
    "answers.jsonl": "34021660a9d11a3ca28abbff679a1a128aa918434688298e22ce76b8a918ae77",
    "pieces.tsv": "8580c6101d6cce63698b44addb0c5410adf7cd1c85098fa8e97aa4bb4b5399ff",
}


def check(cases, rows):
    assert len(cases) == 116 and len(rows) == 232
    for system, block in (("host", rows[::2]), ("phone", rows[1::2])):
        for i, (c, x) in enumerate(zip(cases, block)):
            assert c["i"] == x["i"] == i and x["platform"] == system
            assert x["draft"] and x["key"] == digest(f"{i}\0{x['draft']}".encode())
            assert x["grade"] in ("C", "U", "O")
            assert x["delivered"] == c["expected"]
            v = x["check"]
            assert v["mode"] == "strict" and v["reason"] == c["reason"]
            if i >= 100:
                assert v["decision"] == "defer" and not v["passage_ids"] and not v["history_ids"]
            elif c["reason"] == "supported":
                assert v["passage_ids"] or v["history_ids"]
                assert v["decision"] == ("keep" if x["draft"] == x["delivered"] else "replace")
                if v["decision"] == "keep":
                    assert x["grade"] == "C"
            else:
                assert v["decision"] == "qualify"
            for label, ids in (("passage_ids", x["passages"]), ("history_ids", x["history"])):
                assert len(set(ids)) == len(ids)
                assert v[label] == [j for j in ids if j in v[label]]
            reader = x["reader"]
            if i in (112, 113):
                assert reader["mask"] == 63
                assert (reader["reason"], reader["text"]) == (
                    ("conflict", "The sources conflict. I can't establish a single answer.") if i == 112
                    else ("supported", "Lea is staying in the Iris cabin."))
            else:
                assert (reader["reason"], reader["text"]) == (v["reason"], x["delivered"])
            for arm, t in x["ns"].items():
                assert 0 < t["first"] <= t["complete"] and t["rss_bytes"] > 0
                assert 0 < t["native_ns"] <= t["complete"]
                assert all(t[k] >= 0 for k in ("retrieve_ns", "write_ns", "read_ns", "compare_ns"))
                assert sum(t[k] for k in ("retrieve_ns", "write_ns", "read_ns", "compare_ns")) <= t["native_ns"]
                if arm == "json":
                    assert not t["write_ns"] and t["first"] == t["complete"]
        print(system, "natural paired successes",
              sum(x["grade"] == y["grade"] == "C" for x, y in zip(block[:100:2], block[1:100:2])))
        for lo, hi in ((0, 40), (40, 60), (60, 70), (70, 78), (78, 88), (88, 100), (100, 116)):
            print(lo, hi, Counter(x["grade"] for x in block[lo:hi]))
        for key in ("first", "complete"):
            print("paired strict stream minus shadow", key, median(
                x["ns"]["stream"][key]-x["ns"]["shadow"][key] for x in block[:100]), "ns")
    print("different drafts", [x["i"] for x, y in zip(rows[::2], rows[1::2]) if x["draft"] != y["draft"]])
    for x, y in zip(rows[::2], rows[1::2]):
        if x["key"] == y["key"]:
            assert x["grade"] == y["grade"]


def raw():
    assert digest((RAW/"review.lock").read_bytes()) == "00ea8e0fcfddc1132deebed1741c8ca8ec3dc2918d29d3a600683058a8fb53ce"
    cases = ledger("cases.jsonl")
    frozen = read(RAW/"freeze.json")
    assert cases == frozen["panel"]
    f, = (RAW/"phone").glob("visit-*")
    receipt, setup = read(f/"cleanup.json"), read(f/"setup.json")
    assert receipt["absent"]
    for field in ("config", "identity", "names", "links"):
        assert receipt["before"][field] == receipt["after"][field]
    assert receipt["before"]["identity"] == ["2000", "devonn", "34"]
    for name, h in setup["staged"].items():
        if name.startswith("inputs/"):
            assert digest((RAW/name).read_bytes()) == h
        elif name.endswith(".gguf"):
            assert frozen["build"][name] == h
        else:
            assert frozen["build"]["android/bin/"+name] == h
        assert receipt["removed"][name] == h
    for x in ledger("answers.jsonl"):
        i = x["i"]
        base = RAW/x["platform"]
        for arm in ("stream", "json", "shadow"):
            d = read(base/f"{i}-{arm}.json")
            t = d["trace"]
            assert 0 < d["headers_ns"] <= d["http_ns"] <= d["complete_ns"]
            assert d["ticket_ns"] > 0 and d["status_ns"] > 0 and d["reused"]
            if arm == "json":
                assert not d["events"] and not t["first_ns"] and not d["delta_ns"]
            else:
                assert 0 < t["first_ns"] <= t["native_ns"]
                assert len(d["delta_ns"]) == len(d["events"])-1
                assert sorted(d["delta_ns"]) == d["delta_ns"]
                assert d["headers_ns"] <= d["delta_ns"][0] <= d["first_text_ns"] <= d["http_ns"]
            assert d["reply"]["verification"] == dict(x["check"], mode="shadow" if arm == "shadow" else "strict")
            if x["platform"] == "phone":
                assert digest(bytes.fromhex(d["snapshot"])) == receipt["removed"][f"{i}-{arm}.v3"]
    control = RAW.parent/"verification-cabins"
    assert digest((control/"freeze.json").read_bytes()) == "9f4bb5562678ce14d7c40ed9203fa474c4b0367ab4ee542ea32c64f8dfdc36ce"
    assert digest((control/"record.lock").read_bytes()) == "8ff83a29a3fc862efe92829ce394636a54f12f788008bc50c7ac4a290338f917"
    initial = read(control/"freeze.json")
    assert [q for q, _ in turn(bytes.fromhex(initial["history"]))] == initial["initial"]["facts"]
    print("Raw timing boundaries, staging, snapshots and cabin locks checked")


if __name__ == "__main__":
    assert __debug__ and sys.argv[1:] in ([], ["raw"])
    assert all(digest((HERE/name).read_bytes()) == h for name, h in HASHES.items())
    check(ledger("cases.jsonl"), ledger("answers.jsonl"))
    if sys.argv[1:]:
        raw()
