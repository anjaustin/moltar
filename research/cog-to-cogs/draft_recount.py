"""Recount the four original 100-case panels before strict delivery.

Uses the archived whole-draft grades. The panels have different grammars
and were exposed during development. No model, inference or regrading.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def ledger(path, digest):
    data = (HERE / path).read_bytes()
    assert sha256(data).hexdigest() == digest, path
    return list(map(json.loads, data.splitlines()))


def panels():
    first = ledger("verification/cases.jsonl", "fc482103b74022734f1c563a46f552e9e61081e287441d4e2da7cbe277131435")
    answers = ledger("verification/answers.jsonl", "34021660a9d11a3ca28abbff679a1a128aa918434688298e22ce76b8a918ae77")
    second = ledger("coverage/cases.jsonl", "5d5297ac52cca9488d9b7b42439560881a627c7da0bfabf42cb7110357a1cc3a")
    coverage = ledger("coverage/answers.jsonl", "205a7dd22fb8742bb6a258f342990f1d4d54a1ccf001c4fa7aef5549c13a5268")
    transfer = ledger("transfer/answers.jsonl", "d0f71f9ea2d5073ff22622254b0341c4805363403f7fd96cb0b4a6646525f431")
    for offset, device in enumerate(("host", "phone")):
        rows = answers[offset:200:2]
        assert all(x["platform"] == device for x in rows)
        yield device, "verification", first[:100], rows
        yield device, "coverage", second[:100], [x[device] for x in coverage[:100]]
        for start, name in ((0, "mixed"), (100, "movement")):
            block = transfer[start:start+100]
            yield device, name, [x["case"] for x in block], [x[device] for x in block]


def visible(case, row):
    """Compare selected text, ignoring document order and assistant replies."""
    if "reply" in row:
        passages, history = row["reply"]["passage_ids"], row["reply"]["history_ids"]
    else:
        passages, history = row["passages"], row["history"]
    return sorted(case["docs"][j] for j in passages), [case["history"][j][0] for j in history]


def recount(cases, rows):
    assert len(cases) == len(rows) == 100
    counts = Counter()
    for c, row in zip(cases, rows):
        draft, grade = row["draft"], row["grade"]
        assert row["key"] == sha256(f"{c['i']}\0{draft}".encode()).hexdigest()
        assert grade in ("C", "U", "O")
        ids = row["selections"] if "selections" in row else row["ids"]
        check = row["check"] if "check" in row else row["reply"]["verification"]
        counts["end_token"] += ids[-1] == 7 and 7 not in ids[:-1]
        counts[grade] += 1
        assert check["reason"] == c["reason"] and check["decision"] != "defer"
        if c["reason"] != "supported":
            counts["qualification_" + grade] += 1
        if grade == "C":
            counts["correct_" + check["decision"]] += 1
    for i in range(0, 100, 2):
        a, b = cases[i:i+2]
        assert a["i"] % 2 == 0 and b["i"] == a["i"] + 1
        x, y = rows[i:i+2]
        both = x["grade"] == y["grade"] == "C"
        same = x["draft"] == y["draft"]
        fixed_question = a["question"] == b["question"]
        counts["both_correct"] += both
        if a["expected"] == b["expected"]:
            if fixed_question and visible(a, x) != visible(b, y):
                counts["unchanged_target"] += 1
                counts["unchanged_target_both_correct"] += both
                counts["unchanged_target_identical_drafts"] += same
            continue
        counts["answer_changed"] += 1
        counts["identical_drafts"] += same
        if fixed_question and visible(a, x) != visible(b, y):
            counts["evidence_changed"] += 1
            counts["evidence_identical_drafts"] += same
            counts["evidence_both_correct"] += both
            counts["evidence_changed_draft_failed"] += not same and not both
    return counts


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled.")
    totals = {"host": Counter(), "phone": Counter()}
    for device, panel, cases, rows in panels():
        result = recount(cases, rows)
        totals[device].update(result)
        print(device, panel, json.dumps(result, sort_keys=True))
    for device, counts in totals.items():
        print(device, "total", json.dumps(counts, sort_keys=True))
