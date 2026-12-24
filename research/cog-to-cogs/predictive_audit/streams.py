"""Score the strict streams, including the 16 locked rows per platform."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import application as app
from score import decision, key, snapshot

trial = app.trial
ROOT = app.BASE / "panel"
ARCHIVE = app.BASE.parent / "verification"


def inputs():
    assert trial.sha(ARCHIVE / "indexes.json") == "7e293ce8b1a6c8020ce4777042c95e37f8e64759398e7fc4898c734518feca0b"
    assert trial.sha(trial.HERE / "cases.jsonl") == "fc482103b74022734f1c563a46f552e9e61081e287441d4e2da7cbe277131435"
    assert trial.sha(trial.HERE / "answers.jsonl") == app.prior.REVIEWS
    assert trial.sha(trial.HERE / "pieces.tsv") == "8580c6101d6cce63698b44addb0c5410adf7cd1c85098fa8e97aa4bb4b5399ff"
    assert trial.sha(app.BASE / "paired/freeze.json") == app.FREEZE
    app.inventory(app.BASE / "paired", app.BASE / "paired.sha256", app.PAIRED)
    files = trial.load(ARCHIVE / "indexes.json")["files"]
    assert len(files) == 674 and trial.index_files(ARCHIVE) == files
    cases = list(map(json.loads, (trial.HERE / "cases.jsonl").read_bytes().splitlines()))
    assert [c["i"] for c in cases] == list(range(116))
    assert cases == json.loads(json.dumps(trial.panel()))
    previous = trial.load(app.BASE / "paired/freeze.json")
    assert previous["comparison"] == [c for c in cases if c["i"] in trial.SUBSET]
    assert all(files[k] == v for k, v in previous["inputs"].items())
    assert previous["src"] == trial.source() and previous["models"] == trial.MODELS
    return cases, files, previous


def validate(case, row, platform, tokens):
    i = case["i"]
    assert row["i"] == i and row["arm"] == "stream"
    if platform == "phone":
        assert row["state"]["BatteryLevelLow"] == "false" and row["state"]["Thermal Status"] == "0"
    reply, trace = row["reply"], row["trace"]
    check, text = reply["verification"], reply["response"]
    assert check["mode"] == "strict" and reply["stored"] and reply["finish_reason"] == "stop"
    assert reply["turn"] == len(case["history"])+1 and text
    assert row["events"] == [dict(type="delta", text=text), dict(type="done", result=reply)]
    assert row["reused"] and len(row["delta_ns"]) == 1
    assert min(row["ticket_ns"], row["status_ns"], row["http_ns"]) > 0
    assert 0 < row["first_text_ns"] <= row["complete_ns"] and row["http_ns"] <= row["complete_ns"]
    assert trace["rss_bytes"] > 0 and 0 <= trace["retrieve_ns"] < trace["native_ns"] <= row["complete_ns"]
    assert trace["read_ns"]+trace["compare_ns"]+trace["write_ns"] <= trace["native_ns"]
    assert trace["prompt"][0] == 1 and trace["ids"][-1] == 7 and 7 not in trace["ids"][:-1]
    assert len(trace["prompt"]) == reply["prompt_tokens"]
    assert len(trace["ids"])+reply["prompt_tokens"] <= 3073
    assert b"".join(tokens[t] for t in trace["prompt"][1:]) == app.prior.prompt(case, reply)
    draft = bytes.fromhex(trace["draft"])
    assert b"".join(tokens[t] for t in trace["ids"][:-1]) == draft
    snapshot(row, case, text)
    for field, sources in (("passage_ids", case["docs"]), ("history_ids", case["history"])):
        ids = reply[field]
        assert len(ids) == len(set(ids)) and all(0 <= n < len(sources) for n in ids)
        assert check[field] == [k for k in ids if k in check[field]]
    assert len(reply["passage_ids"]) == reply["passages"] == min(len(case["docs"]), 5)
    assert len(reply["history_ids"]) == reply["history_turns"]
    assert reply["history_ids"] == sorted(reply["history_ids"])
    assert check["decision"] == decision(check["reason"], text == draft.decode())
    if check["decision"] == "defer":
        assert not check["history_ids"] and not check["passage_ids"]
    if check["reason"] == "supported":
        assert check["history_ids"] or check["passage_ids"]
    return draft.decode()


def score():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cases, files, previous = inputs()
    params = trial.load(ROOT / "freeze.json")
    assert params["inputs"] == files and params["paired"] == app.PAIRED
    assert params["new"] == [i for i in range(116) if i not in trial.SUBSET]
    for name in ("PANEL.md", "streams.py"):
        assert params[name] == trial.sha(HERE / name)
    assert params["collect"] == trial.sha(ROOT / "collect.py")
    assert params["build"] == app.BUILD and trial.sha(app.BASE / "native/freeze.json") == app.BUILD
    assert trial.load(ROOT / "phone/visit/setup.json")["freeze"] == trial.sha(ROOT / "freeze.json")
    removed = app.cleanup(ROOT / "phone/visit", {**previous["android"], **files})
    table = [s.split("\t") for s in (trial.HERE / "pieces.tsv").read_text().splitlines()]
    assert {int(i) for i, end, _ in table if int(end)} == {7}
    tokens = {int(i): bytes.fromhex(piece) for i, _, piece in table}
    reviews = {(r["platform"], r["i"]): r for r in
               map(json.loads, (trial.HERE / "answers.jsonl").read_bytes().splitlines())}
    results, records = dict(removed=removed), {}
    for platform in ("host", "phone"):
        assert {f.name for f in (ROOT/platform).glob("*.json")} == {f"{i}-stream.json" for i in params["new"]}
        rows, matched, correct, grades, calls = [], [], [], [], []
        for case in cases:
            i = case["i"]
            base = app.BASE / "paired" if i in trial.SUBSET else ROOT
            row = trial.load(base / platform / f"{i}-stream.json")
            rows.append(row)
            draft = validate(case, row, platform, tokens)
            reply, old = row["reply"], reviews[platform, i]
            check = reply["verification"]
            same = (draft == old["draft"] and key(i, draft) == old["key"] and
                    row["trace"]["ids"] == old["selections"])
            grades.append(old["grade"] if same else "ungraded")
            matched.append(reply["passage_ids"] == old["passages"] and reply["history_ids"] == old["history"])
            correct.append((reply["response"], check["reason"]) == (case["expected"], case["reason"]))
            calls.append(check["decision"])
        records[platform] = rows
        timing = [app.prior.timing(r) for r in rows]
        results[platform] = dict(
            cases=sum(correct[:100]), pairs=sum(all(correct[i:i+2]) for i in range(0, 100, 2)),
            missed=[i for i in range(100) if not correct[i]], decisions=Counter(calls[:100]),
            grades=Counter(grades[:100]), ids_matched=sum(matched),
            ungraded=[i for i, v in enumerate(grades) if v == "ungraded"],
            wrong_approvals=[i for i in range(100) if calls[i] == "keep" and grades[i] in ("O", "U")],
            lost=[i for i in range(100) if grades[i] == "C" and not correct[i]],
            transfer_matches=sum(correct[i] and calls[i] == "defer" for i in range(100, 116)),
            transfer_decisions=Counter(calls[100:]),
            transfer_changes={str(i): rows[i]["reply"]["verification"]["reason"] for i in range(100, 116)
                              if calls[i] != "defer" or not correct[i]},
            median={k: median(v[k] for v in timing) for k in timing[0]})
    pairs = list(zip(records["host"], records["phone"]))
    results["equal"] = {k: sum(a[k] == b[k] for a, b in pairs) for k in ("reply", "snapshot")}
    for k in ("ids", "prompt", "draft"):
        results["equal"][k] = sum(a["trace"][k] == b["trace"][k] for a, b in pairs)
    return results


if __name__ == "__main__":
    print(json.dumps(score(), indent=2, sort_keys=True))
