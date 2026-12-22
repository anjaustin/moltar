"""Replay the new rule on previously scored drafts without touching their grades."""
from collections import Counter
import json

import cross
import grounding
import reread
from study import HERE


def historical():
    sheets, old, _ = reread.inputs()
    for sheet in sheets:
        for k, entry in sheet.items():
            yield "facts", entry["question"], entry["docs"], entry["answer"], old[k]
    for line in (HERE/"cross.jsonl").read_text().splitlines():
        row = json.loads(line)
        for j, name in enumerate(cross.NAMES):
            question = row["questions"][j]
            docs = row["docs"]
            proof = grounding.derive(question, docs)
            assert proof and [proof.values()[slot] for slot in row["slots"]] == row["target"]
            for e in row[name]["endings"]:
                text = row[name]["answer"].encode()[:e["end"]].decode()
                yield "cross", question, docs, text, dict(approved=e["checked"],
                                                         passed=cross.passed(e["marks"], j))


def report():
    probes, facts, red = Counter(), Counter(), Counter()
    for case, old in zip(cross.probes(), cross.paired_checks()):
        for k in ("good", "bad"):
            probes["checked_"+k] += old[k]["checked"]
            q, docs, text = case["question"], case["docs"], case[k]
            action, out = grounding.resolve(q, docs, text)
            assert (action, out) == grounding.resolve(q, docs[::-1], text)
            probes["grounded_"+k] += action == "keep"
            probes["deferred_"+k] += action == "defer"
    for study, q, docs, text, old in historical():
        counts = facts if study == "facts" else red
        action, out = grounding.resolve(q, docs, text)
        assert (action, out) == grounding.resolve(q, docs[::-1], text)
        counts["endings"] += 1
        counts["passing"] += old["passed"]
        counts["defer"] += action == "defer"
        counts["defer_passing"] += action == "defer" and old["passed"]
        for name, approved in (("checked", old["approved"]), ("grounded", action == "keep")):
            counts[name+"_approved"] += approved
            counts[name+"_wrong"] += approved and not old["passed"]
            counts[name+"_missed"] += not approved and old["passed"]
    return dict(written=probes, facts=facts, cross=red)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    print(json.dumps(report(), indent=2))
