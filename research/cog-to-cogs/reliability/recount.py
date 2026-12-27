"""Check notes separately from archived whole-answer judgments."""
import argparse
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from replay import cases, LOCKS
from delivery import check_delivery
from handset import check as check_handset


def check_note(tools, case, row):
    if "history" in case:
        line = sp.check_output([tools/"test_session", "--name", case["q"], *case["history"]], text=True)
        source, note = line.rstrip("\n").split("\t")
        assert [int(source)] == row["after"]["history_ids"] and note == row["note"]
        return 0
    orders = list(permutations(case["docs"]))
    for order in orders:
        note = sp.check_output([tools/"test_prompt_builder", "--note", case["q"], *order], text=True)
        assert note.rstrip("\n") == row["note"], (case, order, note)
    return len(orders)


def check_response(case, recorded, live):
    # Timings may vary. Any change in text needs a new whole-answer review.
    assert live["response"] == recorded["response"] and live["prompt_tokens"] == recorded["prompt_tokens"]
    assert live["prompt_tokens"] > 0 and live["response"]
    if "docs" in case:
        assert 0 < live["first_ns"] <= live["stream_ns"] and live["json_ns"] > 0
        assert live["passage_ids"] == recorded["passage_ids"]
        assert sorted(live["passage_ids"]) == list(range(len(case["docs"])))
    else:
        assert live["history_ids"] == recorded["history_ids"]
        assert live["history_ids"] and all(i in range(len(case["history"])) for i in live["history_ids"])


def reference(row, mode):
    if mode == "default":
        return "after" if "passage_ids" in row["before"] else "before"
    return mode


def report(name, rows, mode):
    before = [not r["before_error"] for r in rows]
    after = [not r[reference(r, mode) + "_error"] for r in rows]
    fixed = sum(not b and a for b, a in zip(before, after))
    lost = sum(b and not a for b, a in zip(before, after))
    added = [r for r in rows if reference(r, mode) == "after"
             and r["note"] and not r["note"].startswith("Total: ")]
    copied = sum(r["note"] in r["after"]["response"] for r in added)
    detail = f"; full note present in {copied}/{len(added)} guided replies" if added else ""
    label = "default" if mode == "default" else "--answer-notes"
    print(f"{name} ({label}): {sum(before)}/{len(rows)} -> {sum(after)}/{len(rows)}; "
          f"repaired {fixed}, lost {lost}{detail}")
    if name == "pairs":
        old = {i for i in range(10) if all(before[2*i:2*i+2])}
        new = {i for i in range(10) if all(after[2*i:2*i+2])}
        print(f"both correct: {len(old)}/10 -> {len(new)}/10; repaired {len(new-old)}, lost {len(old-new)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=Path, help="directory with test_session and test_prompt_builder")
    parser.add_argument("--live", type=Path, help="replay directory for --answer-notes")
    parser.add_argument("--default", type=Path, help="replay directory for the counts-only default")
    parser.add_argument("--baseline", type=Path, help="replay directory for --no-answer-notes")
    parser.add_argument("--handset", type=Path, help="directory with handset.py records to compare")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable assertions")
    digests = {name: digest for digest, name in
               (line.split() for line in (HERE/"results.sha256").read_text().splitlines())}
    archives = {}
    for name in ("results.jsonl", "delivery.jsonl", "host-default.jsonl", "handset.jsonl"):
        data = (HERE/name).read_bytes()
        assert sha256(data).hexdigest() == digests[name]
        archives[name] = list(map(json.loads, data.splitlines()))
    build = (HERE/"android-build.json").read_bytes()
    assert sha256(build).hexdigest() == digests["android-build.json"]
    assert json.loads(build)["checkpoints"] == {k: v for k, v in LOCKS.items() if k.endswith(".gguf")}
    check_delivery(archives["delivery.jsonl"])
    assert sha256((HERE/"PROTOCOL.md").read_bytes()).hexdigest() == \
        "4d4f96bef8bdd159fb3260dcefb017b3f3f8e7afc203ba3718c271ee743f1849"
    panels = {name: list(cases(name)) for name in ("counts", "pairs")}
    frozen = json.dumps(panels["counts"] + panels["pairs"], sort_keys=True).encode()
    assert sha256(frozen).hexdigest() == "a59853e9cb947b9e0cf67cdf0672d6177508db0e118220495eb21221468f9b07"
    results = archives["results.jsonl"]
    assert len(results) == 68
    host = archives["host-default.jsonl"]
    assert [r["i"] for r in host] == list(range(len(results)))
    for row in archives["delivery.jsonl"]:
        i = row["i"]
        if i < 48 and row["notes"] == (reference(results[i], "default") == "after"):
            assert all(row[k] == host[i][k] for k in ("token_hash", "snapshot"))
    for panel, inputs in panels.items():
        rows = [r for r in results if r["panel"] == panel]
        assert len(inputs) == len(rows) == (48 if panel == "counts" else 20)
        for side, directory in (("before", args.baseline), ("default", args.default), ("after", args.live)):
            if not directory:
                continue
            live = list(map(json.loads, (directory/(panel+".jsonl")).read_bytes().splitlines()))
            assert len(live) == len(rows)
            for case, row, new in zip(inputs, rows, live):
                assert new["i"] == row["i"]
                check_response(case, row[reference(row, side)], new)
            print(f"{panel}: {len(rows)} live {side} replies, lengths and IDs match")
        orders = 0
        for i, (case, row) in enumerate(zip(inputs, rows)):
            assert row["i"] == row["before"]["i"] == row["after"]["i"] == i
            before, after = row["before"], row["after"]
            check_response(case, before, before)
            check_response(case, after, after)
            if "docs" in case:
                assert before["passage_ids"] == after["passage_ids"]
            if "baseline" in case:
                assert before["response"] == case["baseline"] and before["passage_ids"] == case["ids"]
                assert case["correct"] == (not row["before_error"])
            if before["response"] == after["response"]:
                assert bool(row["before_error"]) == bool(row["after_error"])
            if not row["note"] or row["note"].startswith("Total: "):
                assert before["response"] == after["response"] and before["prompt_tokens"] == after["prompt_tokens"]
            if args.tools:
                orders += check_note(args.tools, case, row)
        if args.tools:
            assert orders == (82 if panel == "counts" else 16)
            print(f"{panel}: all notes match, {orders} passage orders")
        for mode in ("default", "after"):
            if panel == "counts":
                report("archived counts", rows[:44], mode)
                report("name questions", rows[44:], mode)
            else:
                report(panel, rows, mode)
    # Pool by question type only after reporting the two panels separately.
    counts = [r for r in results if "passage_ids" in r["before"]]
    names = [r for r in results if "history_ids" in r["before"]]
    assert (len(counts), len(names)) == (56, 12)
    report("all counts", counts, "default")
    report("all names", names, "default")
    report("all names", names, "after")
    check_handset(archives["handset.jsonl"], host, results, archives["delivery.jsonl"])
    if args.handset:
        live = list(map(json.loads, (args.handset/"handset.jsonl").read_bytes().splitlines()))
        live_host = list(map(json.loads, (args.handset/"host-default.jsonl").read_bytes().splitlines()))
        assert live_host == host, "Host token or session digests changed; review the new run"
        check_handset(live, live_host, results, archives["delivery.jsonl"])


if __name__ == "__main__":
    main()
