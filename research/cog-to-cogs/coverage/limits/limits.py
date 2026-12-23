"""Post-trial regression; reuse the original transport, ownership and recorder."""
from pathlib import Path
from statistics import median
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"verification"))
import run as r
import phone
import score

source = r.source


def sources():
    additions = (HERE/"limits.py", HERE/"tests.c", HERE/"PROTOCOL.md", HERE.parent/"partial.c")
    return {**source(), **{str(p.relative_to(r.ROOT)): r.sha(p) for p in additions}}


def cases():
    rows = []
    conflict = "The sources conflict. I can't establish a single answer."
    unknown = "The number of red fish cannot be determined."
    for n, red, tall, overlap, answer in (
            (1, "some", "some", 0, "conflict"), (2, "some", "some", 0, 1),
            (1, None, "some", 0, 0), (1, None, "some", 1, 1),
            (1, "some", None, 0, 1), (2, "some", None, 0, "unknown"),
            (1, "some", 1, None, 1), (2, "some", 1, None, "unknown"),
            (0, "some", None, None, "conflict"), (1, "some", None, None, 1),
            (4, None, 3, 1, 2), (4, None, 3, 2, 3),
            (4, "some", 4, 0, "conflict"), (4, "some", 4, 1, 1)):
        facts = [f"The Lake has {n} fish in total."]
        for label, value in (("red", red), ("large", tall)):
            if value is not None:
                facts.append(f"The Lake holds {value} {label} fish.")
        rule = "The red and large groups cover all fish at the Lake. "
        rule += ("The number belonging to both groups is unknown." if overlap is None else
                 f"Exactly {overlap} belong to both groups.")
        response = conflict if answer == "conflict" else facts[0]+" "+(
            unknown if answer == "unknown" else f"The Lake has {answer} red fish.")
        rows.append(([" ".join(facts), rule], answer if isinstance(answer, str) else "supported", response))
    for overlap in (0, 2):
        docs = ["The Lake holds 3 red fish and 4 large fish.",
                f"The red and large groups cover all fish at the Lake. Exactly {overlap} belong to both groups.",
                "Correction for the Lake: both counts are obsolete. The final total is 1, including 1 that are red."]
        rows.append((docs, "source", "I can't verify the wording of the evidence.") if overlap else
                    (docs, "supported", "The Lake has 1 fish in total. The Lake has 1 red fish."))
    return [dict(i=i, question="How many fish does the Lake have, and how many are red?",
                 docs=docs, history=[], expected=answer, reason=reason)
            for i, (docs, reason, answer) in enumerate(rows)]


def arms(i, mobile):
    return ["stream", "json", "release", "cli"] if i in (0, 1, 5, 15) else ["stream"]


def audit(out):
    plan = r.load(out/"freeze.json")
    assert plan["source"] == sources() and plan["panel"] == cases()
    assert all(plan["build"][k] == v for k, v in r.MODELS.items())
    indexes = r.load(out/"indexes.json")
    assert indexes["files"] == r.index_files(out) and indexes["freeze"] == r.sha(out/"freeze.json")
    visit, = (out/"phone").glob("visit-*")
    setup, cleanup = r.load(visit/"setup.json"), r.load(visit/"cleanup.json")
    assert cleanup["absent"] and setup["freeze"] == indexes["freeze"]
    assert cleanup["before"]["identity"] == ["2000", "devonn", "34"]
    for k in ("names", "config", "identity", "links"):
        assert cleanup["before"][k] == cleanup["after"][k]
    for f, h in setup["staged"].items():
        want = indexes["files"].get(f) or plan["build"][f if f in r.MODELS else "android/bin/"+f]
        assert want == h == cleanup["removed"][f]
    print("phone files staged, removed", len(setup["staged"]), len(cleanup["removed"]))
    for platform in ("host", "phone"):
        rows = []
        for c in cases():
            i = c["i"]
            paths = {a: r.load(out/platform/f"{i}-{a}.json") for a in arms(i, platform == "phone")}
            reader = r.load(out/f"reader-{i}.json")
            row = paths["stream"]
            rows.append(row)
            reply = row["reply"]
            v = reply["verification"]
            assert reader["text"] == reply["response"] == c["expected"]
            assert reader["reason"] == v["reason"] == c["reason"]
            assert reply["stored"] and reply["finish_reason"] == "stop" and reply["turn"] == 1
            assert sorted(reply["passage_ids"]) == list(range(len(c["docs"])))
            assert not reply["history_ids"] and not v["history_ids"] and v["mode"] == "strict"
            assert v["passage_ids"] == ([] if c["reason"] == "source" else reply["passage_ids"])
            assert reader["mask"] == (1 << len(v["passage_ids"]))-1
            assert row["events"] == [dict(type="delta", text=c["expected"]), dict(type="done", result=reply)]
            assert 0 < row["first_text_ns"] <= row["complete_ns"]
            if platform == "phone":
                host = r.load(out/f"host/{i}-stream.json")
                assert host["snapshot"] == row["snapshot"] and host["reply"] == reply
                assert host["trace"]["prompt"] == row["trace"]["prompt"]
            for arm, rec in paths.items():
                assert rec["arm"] == arm and rec["i"] == i and rec["snapshot"] == row["snapshot"]
                score.snapshot(rec, c, c["expected"])
                if platform == "phone":
                    assert rec["state"]["Thermal Status"] == "0" and rec["state"]["BatteryLevelLow"] == "false"
                if arm == "cli":
                    assert rec["stdout"] == c["expected"]+"\n" and rec["verification"] == v
                    continue
                assert rec["reply"] == reply and rec["reused"] and rec["ticket_ns"] > 0
                if arm != "release":
                    t = rec["trace"]
                    assert t["ids"][-1] == 7 and 7 not in t["ids"][:-1]
                    assert 0 < t["native_ns"] <= rec["complete_ns"]
                    assert all(t[k] == row["trace"][k] for k in ("prompt", "ids", "draft"))
                    assert v["decision"] == score.decision(v["reason"], bytes.fromhex(t["draft"]).decode() == c["expected"])
        print(platform, len(rows), "exact strict results; stream medians ns",
              {k: median(x[k] for x in rows) for k in ("first_text_ns", "complete_ns")},
              "residual", median(x["complete_ns"]-x["trace"]["native_ns"]+x["trace"]["write_ns"] for x in rows))


if __name__ == "__main__":
    assert __debug__
    action, path, *args = sys.argv[1:]
    out = Path(path).resolve()
    r.arms, r.source, r.panel = arms, sources, cases
    if action in ("check", "seal"):
        files = {str(p.relative_to(out)): r.sha(p) for p in out.rglob("*.json")}
        if action == "seal":
            r.save(out/"records.lock", files)
        assert files == r.load(out/"records.lock")
        audit(out)
    else:
        lab = Path(args[0]).resolve()
        if action == "freeze":
            sp.run([lab/"bin/test_facts"], check=True)
            r.freeze(lab, out)
        elif action == "phone":
            phone.collect(lab, out, args[1])
        else:
            {"prepare": r.prepare, "host": r.host}[action](lab, out)
