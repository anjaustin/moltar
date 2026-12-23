"""Verify raw traces, bind complete-answer reviews and replay trial 1."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys

import run as r


def key(i, text):
    return hashlib.sha256(str(i).encode()+b"\0"+text.encode()).hexdigest()


def snapshot(row, case, text):
    data = bytes.fromhex(row["snapshot"])
    pairs = case["history"] + [[case["question"], text]]
    n = len(pairs)
    assert struct.unpack_from("<4I", data) == (0x4d4f4c54, 3, n, n)
    p = 32+128*n
    for q, a in pairs:
        q, a = q.encode(), a.encode()
        assert struct.unpack_from("<III", data, p) == (len(q), len(a), 1)
        p += 12
        assert data[p:p+len(q)+len(a)] == q+a
        p += len(q)+len(a)
    assert p == len(data)


def decision(reason, same):
    if reason in ("question", "source", "incomplete"):
        return "defer"
    if reason == "supported":
        return "keep" if same else "replace"
    assert reason in ("missing", "unknown", "conflict", "tie")
    return "qualify"


def validate(case, rows, phone):
    i = case["i"]
    base = rows["shadow"]
    draft = bytes.fromhex(base["trace"]["draft"]).decode()
    strict = rows["stream"]
    verified = strict["reply"]["verification"]
    for arm, row in rows.items():
        assert row["i"] == i and row["arm"] == arm
        if phone:
            assert row["state"]["Thermal Status"] == "0" and row["state"]["BatteryLevelLow"] == "false"
        if arm == "cli":
            assert row["verification"] == verified and row["stdout"] == strict["reply"]["response"]+"\n"
            assert row["snapshot"] == strict["snapshot"]
            continue
        result = row["reply"]
        text = result["response"]
        snapshot(row, case, text)
        assert result["stored"] and result["finish_reason"] == "stop" and result["turn"] == len(case["history"])+1
        assert row["ticket_ns"] > 0 and row["reused"] and row["complete_ns"] >= row["http_ns"] > 0
        assert len(set(result["passage_ids"])) == result["passages"] == min(len(case["docs"]), 5)
        assert all(0 <= j < len(case["docs"]) for j in result["passage_ids"])
        assert sorted(set(result["history_ids"])) == result["history_ids"]
        assert all(0 <= j < len(case["history"]) for j in result["history_ids"])
        assert len(result["history_ids"]) == result["history_turns"]
        if arm in ("shadow", "stream"):
            events = row["events"]
            assert events[-1] == dict(type="done", result=result)
            assert all(e["type"] == "delta" and e["text"] for e in events[:-1])
            assert "".join(e["text"] for e in events[:-1]) == text
            assert len(row["delta_ns"]) == len(events)-1
            assert (not text or 0 < row["first_text_ns"] <= row["complete_ns"])
            if arm == "stream":
                assert len(events) == 2
        else:
            assert not row["events"] and not row["delta_ns"]
        if arm in ("json", "stream", "shadow"):
            t = row["trace"]
            assert t["ids"][-1] == 7 and 7 not in t["ids"][:-1]
            assert len(t["prompt"]) == result["prompt_tokens"]
            assert len(t["ids"])+len(t["prompt"]) <= 3073
            assert t["rss_bytes"] > 0 and t["retrieve_ns"] < t["native_ns"] <= row["complete_ns"]
            assert t["read_ns"]+t["compare_ns"]+t["write_ns"] <= t["native_ns"]
            assert all(t[k] == base["trace"][k] for k in ("ids", "prompt", "draft"))
            assert result["verification"] == dict(verified, mode="shadow" if arm == "shadow" else "strict")
        if arm in ("off", "old", "shadow"):
            assert text == draft and row["snapshot"] == base["snapshot"]
            assert {k: v for k, v in result.items() if k != "verification"} == {
                k: v for k, v in base["reply"].items() if k != "verification"}
            assert ("verification" in result) == (arm == "shadow")
        else:
            assert result == strict["reply"] and row["snapshot"] == strict["snapshot"]
        for k in ("passage_ids", "history_ids"):
            assert base["reply"][k] == result[k]
            assert verified[k] == [j for j in result[k] if j in verified[k]]
    assert verified["decision"] == decision(verified["reason"], draft == strict["reply"]["response"])
    if verified["decision"] == "defer":
        assert not (verified["passage_ids"] or verified["history_ids"])
    if verified["reason"] == "supported":
        assert verified["passage_ids"] or verified["history_ids"]
    return draft


def checked(out, systems):
    meta = r.load(out/"freeze.json")
    assert meta["panel"] == json.loads(json.dumps(r.panel())) and meta["source"] == r.source()
    assert all(meta["build"][k] == h for k, h in r.MODELS.items())
    indexes = r.load(out/"indexes.json")
    assert indexes["freeze"] == r.sha(out/"freeze.json") and r.index_files(out) == indexes["files"]
    if "phone" in systems:
        visits = list((out/"phone").glob("visit-*"))
        assert visits
        for visit in visits:
            receipt, setup = r.load(visit/"cleanup.json"), r.load(visit/"setup.json")
            assert receipt["absent"] and all(receipt["before"][k] == receipt["after"][k]
                                            for k in ("names", "links", "config", "identity"))
            assert setup["freeze"] == indexes["freeze"]
            assert all(receipt["removed"][k] == h for k, h in setup["staged"].items())
    for c in meta["panel"]:
        i = c["i"]
        reader = r.load(out/f"reader-{i}.json")
        assert 0 <= reader["mask"] < 1 << (len(c["docs"])+len(c["history"]))
        for system in systems:
            rows = {a: r.load(out/system/f"{i}-{a}.json") for a in r.arms(i, system == "phone")}
            yield c, system, rows, validate(c, rows, system == "phone"), reader


def review(records):
    unique = {}
    for c, _, _, draft, _ in records:
        k = key(c["i"], draft)
        if k not in unique:
            unique[k] = dict(i=c["i"], draft=draft, target=c["target"],
                             grade="C" if c["i"] < 100 and draft == c["expected"] else "")
    return unique


def milliseconds(rows, arm):
    values = []
    for row in rows:
        t = row[arm]["trace"]
        result = row[arm]
        times = dict(complete=result["complete_ns"], first_text=result["first_text_ns"],
                     ticket=result["ticket_ns"], native=t["native_ns"], retrieval=t["retrieve_ns"],
                     outside=result["complete_ns"]-t["native_ns"]+t["write_ns"],
                     reader=t["read_ns"], compare=t["compare_ns"], writes=t["write_ns"])
        values.append(times)
    return {k: statistics.median(t[k] for t in values)/1e6 for k in values[0]}


def score(records, grades):
    for platform in ("host", "phone"):
        samples = [x for x in records if x[1] == platform]
        for scope, cases in (("panel", samples[:100]), ("transfer", samples[100:])):
            strict, alone, original, actions, bad = [], [], [], [], []
            for c, _, rows, draft, reader in cases:
                grade = grades[key(c["i"], draft)]["grade"]
                final = rows["stream"]["reply"]
                v = final["verification"]
                ok = final["response"] == c["expected"] and v["reason"] == c["reason"]
                if not ok:
                    bad.append([c["i"], final["response"], v["reason"]])
                strict.append(ok)
                original.append(grade)
                alone.append(reader["text"] == c["expected"] and reader["reason"] == c["reason"])
                actions.append(v["decision"])
            print(platform, scope, "draft", Counter(original), "reader expected", sum(alone),
                  "delivered expected", sum(strict), Counter(actions), "mismatches", bad)
            if scope == "panel":
                print("pairs", sum(a and b for a, b in zip(strict[::2], strict[1::2])),
                      "gained", sum(g != "C" and ok for g, ok in zip(original, strict)),
                      "lost", sum(g == "C" and not ok for g, ok in zip(original, strict)),
                      "bad approvals", sum(a == "keep" and g != "C" for a, g in zip(actions, original)))
                paths = [x[2] for x in cases]
                for arm in ("shadow", "stream", "json"):
                    print(arm, milliseconds(paths, arm), "peak RSS median bytes",
                          statistics.median(x[arm]["trace"]["rss_bytes"] for x in paths))
    for k in ("ids", "draft", "prompt"):
        print("matched", k, sum(h[2]["shadow"]["trace"][k] == p[2]["shadow"]["trace"][k]
                                for h, p in zip(records[::2], records[1::2])))


def main(out, action):
    records = list(checked(out, ("host",) if action == "host" else ("host", "phone")))
    answers = review(records)
    if action in ("host", "review"):
        for k, v in answers.items():
            if not v["grade"]:
                print(v["i"], k[:10], repr(v["draft"]), "|", v["target"])
        return
    lock = out/"review.lock"
    grades = r.load(out/"reviews.json")
    assert grades.keys() == answers.keys()
    for k, g in grades.items():
        assert g["grade"] in ("C", "O", "U") and g == dict(answers[k], grade=g["grade"])
        assert not answers[k]["grade"] or g["grade"] == "C"
    digests = {str(f.relative_to(out)): r.sha(f) for f in out.rglob("*.json")}
    if action == "seal":
        r.save(lock, dict(utc=r.now(), hashes=digests))
        print("Sealed", r.sha(lock))
        return
    assert action == "score" and r.load(lock)["hashes"] == digests
    score(records, grades)


if __name__ == "__main__":
    assert __debug__
    main(Path(sys.argv[1]), sys.argv[2])
