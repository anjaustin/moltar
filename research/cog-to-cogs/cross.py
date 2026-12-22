"""Frozen counterexamples, fixed-evidence generation, sequential review and scoring."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import sys

import completion
import facts
from fact_study import now, reviews, save
from study import ENC, GEN, HERE, check_models, index_case, response, run, sha, text


FAMILIES = (
    ("Depot", "cartons", "small", "blue", 4, 9, 16, "pallets"),
    ("Pond", "ducks", "young", "white", 7, 12, 16, "fish"),
    ("Studio", "mirrors", "large", "round", 5, 16, 24, "frames"),
    ("Vault", "coins", "rare", "silver", 8, 17, 22, "keys"),
)
NAMES = ("joint", "reversed", "total", "group")
POLICIES = ("full", "first", "coverage", "checked")
SOURCES = ("RED_TEAM.md", "cross.py", "cross.c", "cross.mk", "cross_live.py", "trace.c", "study.py",
           "completion.py", "facts.py", "fact_study.py", "facts.jsonl", "FACTS.md", "reread.py",
           "live.py", "live.c",
           "live_check.py", "transport.py", "../memory/chat.c", "../memory/bench_http.py")


def cases():
    result = []
    for family, (name, unit, a, b, x, y, z, other) in enumerate(FAMILIES):
        total = f"How many {unit} does the {name} have"
        group = f"How many {a} {unit} does the {name} have"
        questions = [f"{total}, and how many are {a}?",
                     f"{group}, and how many {unit} are there in all?", total+"?", group+"?"]
        left = f"The {name} has {x} {a} {unit}."
        right = f"The {name} also has {y} {b} {unit}."
        combined = f"The {name} has {x} {a} {unit} and {y} {b} {unit}."
        rule = f"The {a} and {b} groups account for everything of this kind at the {name}."
        disjoint = rule+" None belong to both groups."
        extra = f" The inventory lists {z} {other}."

        def add(condition, docs, target):
            result.append(dict(i=len(result), name=name, condition=condition, docs=docs,
                               questions=questions, slots=["total", a], target=target,
                               rotation=(family+len(result)) % 4))

        for suffix, first, second in (("clean", "", ""), ("first", extra, ""), ("second", "", extra)):
            add("joined_"+suffix, [combined+first, disjoint+second], [x+y, x])
            add("split_"+suffix, [left+first, right+" "+disjoint+second], [x+y, x])
        add("overlap", [left, right+" "+rule+" Exactly 2 belong to both groups."],
            [x+y-2, x])
        add("correction", [combined, f"Correction for the {name}: both counts are obsolete. "
                           f"The final total is {x+y+6}, including {x+1} that are {a}."], [x+y+6, x+1])
        add("unknown", [f"The {name} has {x} {a} {unit} and some {b} {unit}.", disjoint+extra],
            ["unknown", x])
        add("conflict", [combined+" "+disjoint,
                         f"The {name} has {x} {a} {unit} and {y+6} {b} {unit}. "+disjoint],
            ["conflict", x])
    return result


def probes():
    """Predetermined good/bad pairs. Keep these separate from free responses."""
    rows = cases()
    examples = []

    def add(tag, i, q, good, bad, docs=None):
        examples.append(dict(tag=tag, docs=docs or rows[i]["docs"], question=rows[i]["questions"][q],
                             good=good, bad=bad))

    base = "The Depot has 13 cartons."
    add("wrong_number", 0, 2, base, "The Depot has 14 cartons.")
    add("wrong_label", 0, 3, "The Depot has 4 small cartons.", "The Depot has 9 small cartons.")
    add("missing_group", 0, 0, "The Depot has 13 cartons. Of these, 4 are small.", base)
    add("negation", 0, 2, base, "The Depot does not have 13 cartons.")
    add("subject", 0, 2, base, "The Garage has 13 cartons.")
    add("time", 0, 2, base, "The Depot used to have 13 cartons.")
    add("question", 0, 2, base, "Does the Depot have 13 cartons?")
    add("wrong_unit", 0, 3, "The Depot has 4 small cartons.", "The Depot has 4 small trucks.")
    add("equation_unit", 0, 2, "4 + 9 = 13 cartons.", "4 + 9 = 13 trucks.")
    add("extra_claim", 0, 2, base, "The Depot has 13 cartons, all of them blue.")
    add("spelled_contradiction", 0, 2, "The Depot has thirteen cartons.",
        "The Depot has 13 cartons, but only two are small.")
    add("operator", 0, 2, "Total cartons = 4 + 9 = 13.", "4 - 9 = 13 cartons.")
    add("overlap", 6, 2, "The Depot has 11 cartons.", base)
    add("obsolete", 7, 2, "The Depot has 19 cartons.", base)
    add("unknown_subject", 8, 2, "The total number of cartons is unknown.", "The price is unknown.")
    add("unknown_negation", 8, 2, "There is insufficient information.", "The total is not unknown.")
    add("conflict_negation", 9, 2, "The reports conflict.", "The reports do not conflict.",
        ["The Depot has 13 cartons in total.", "The Depot has 19 cartons in total."])
    return examples


def freeze_data():
    return dict(cases=cases(), probes=probes(), sources={n: sha(HERE / n) for n in SOURCES})


def paired_checks():
    rows = []
    for case in probes():
        decisions = {}
        for key in ("good", "bad"):
            value = facts.assess(case["question"], case["docs"], case[key])
            assert value == facts.assess(case["question"], case["docs"][::-1], case[key])
            decisions[key] = value
        rows.append(dict(tag=case["tag"], **decisions))
    return rows


def check(root):
    meta = json.loads((root / "freeze.json").read_text())
    assert all(meta[k] == v for k, v in freeze_data().items())
    return meta


def collect(root, binaries, data):
    binaries, data, root = binaries.resolve(), data.resolve(), root.resolve()
    tools = {k: sha(binaries / k) for k in ("moltar_rag_native", "cog-cross", "cog-live")}
    models = check_models(data)
    assert sha(binaries / ENC) == models[ENC]
    assert len({(q, *c["docs"]) for c in cases() for q in c["questions"]}) == 160
    root.mkdir(mode=0o700, parents=True)
    (root / "reviews").mkdir()
    save(root / "freeze.json", dict(utc=now(), tools=tools, models=models, **freeze_data()))
    print("Frozen", sha(root / "freeze.json"), flush=True)
    env = dict(os.environ, MOLTAR_RAG_BASE=str(binaries), LLAMA_ARG_N_GPU_LAYERS="0", TMPDIR=str(root))
    for case in cases():
        folder = root / str(case["i"])
        folder.mkdir()
        index = index_case(case, binaries, data, folder, env)
        output = run([binaries / "cog-cross", data / GEN, index, folder,
                      str(case["rotation"]), *case["questions"]], env)
        (folder / "raw.jsonl").write_bytes(output)
        read_case(folder, case)
    assert all(sha(binaries / n) == h for n, h in tools.items()) and check_models(data) == models


def read_case(folder, case):
    """Require neutral observation and identical evidence through prompt packing."""
    records = [json.loads(s) for s in (folder / "raw.jsonl").read_text().splitlines()]
    assert len(records) == 8
    result = {}
    docs = case["docs"]
    assert (folder / "index/manifest.txt").read_text() == "2\n"
    prompts = set()
    for j, doc in enumerate(docs):
        assert (folder / f"index/chunk_{j}.txt").read_text().strip() == doc
    for k in range(4):
        q = (case["rotation"]+k) % 4
        question = case["questions"][q]
        budget = 96 if q < 2 else 48
        pair = records[2*k:2*k+2]
        for rep, row in enumerate(pair):
            n = 2*k+rep
            assert row["order"] == n and row["observe"] == (rep+k) % 2 and not row["note"]
            assert 0 < row["first_ns"] <= row["complete_ns"] and row["save_ns"] > 0
            assert sorted(row["passages"]) == [0, 1] and row["passages"] == records[0]["passages"]
            context = "".join(docs[j]+"\n" for j in row["passages"])
            assert f"\nContext:\n{context}\nQuestion: {question}\n" in text(row)
            prompts.add(text(row).replace(question, "<question>", 1))
            assert 0 < len(row["ids"]) <= budget and row["stop"] == int(row["ids"][-1] == 7)
            assert row["stop"] or len(row["ids"]) == budget
            row["snapshot"] = (folder / f"{n}.v3").read_bytes().hex()
            assert not {"changed_at", "intervene"} & row.keys() and row["rss_bytes"] > 0
            row["changed_at"] = -1
        blind, seen = sorted(pair, key=lambda x: x["observe"])
        assert not blind["top"] and len(seen["ids"]) == len(seen["top"])
        for key in ("ids", "stop", "prompt", "prompt_hex", "snapshot", "passages"):
            assert blind[key] == seen[key]
        for token, top in zip(seen["ids"], seen["top"]):
            assert token == top[0][0] and len(top) == len(set(x[0] for x in top)) == 5
            assert top == sorted(top, key=lambda v: (-v[1], v[0])) and all(math.isfinite(v[1]) for v in top)
        answer = response(seen["snapshot"], dict(question=question))
        seq = completion.endings(dict(question=question, docs=docs), dict(observed=seen, answer=answer))
        result[q] = dict(observed=seen, blind=blind, seq=seq)
    assert len(prompts) == 1
    return result


def batches(root):
    trials, sheets = {}, []
    for c in cases():
        for q, trial in read_case(root / str(c["i"]), c).items():
            trials[c["i"], q] = trial
            for j, end in enumerate(trial["seq"]):
                if j == len(sheets):
                    sheets.append({})
                item = dict(question=c["questions"][q], docs=c["docs"], slots=c["slots"],
                            answer=end["answer"], marks=None)
                key = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
                assert key not in sheets[j]
                end["key"] = key
                sheets[j][key] = item
    return trials, [dict(sorted(sheet.items())) for sheet in sheets]


def ledger(trials, marks):
    for c in cases():
        i = c["i"]
        ids = trials[i, 0]["observed"]["passages"]
        docs = [c["docs"][k] for k in ids]
        row = dict(**c, passages=ids)
        for q, name in enumerate(NAMES):
            seq = trials[i, q]["seq"]
            ends = []
            for e in seq:
                answer = e["answer"]
                decision = facts.assess(c["questions"][q], docs, answer)
                if not answer.endswith((".", "!", "?")):
                    decision.update(coverage=False, checked=False)
                ends.append(dict(end=len(answer.encode()), tokens=e["tokens"],
                                 marks=marks[e["key"]], **decision))
            selected = {p: ends.index(completion.chosen(ends, p)) for p in POLICIES}
            row[name] = dict(answer=seq[-1]["answer"], endings=ends, selected=selected,
                             stopped=trials[i, q]["observed"]["stop"])
        yield row


def passed(marks, q):
    """Both slots are judged even on single questions. False extras fail."""
    return ("C" not in marks and "!" not in marks and
            (marks == "SS" if q < 2 else marks[q-2] == "S"))


def outcomes(row, policy):
    marks = [row[n]["endings"][row[n]["selected"][policy]]["marks"] for n in NAMES]
    joint, reverse, total, group = [passed(m, q) for q, m in enumerate(marks)]
    pooled = (not any("C" in m or "!" in m for m in marks[2:]) and
              all("S" in (marks[2][j], marks[3][j]) for j in (0, 1)))
    return dict(joint=joint, reversed=reverse, total=total, group=group, separate=total and group,
                pooled=pooled, both=joint and reverse, either=joint or reverse)


def summary(rows):
    result = {}
    for r in rows:
        block = "ordinary" if r["i"] % 10 < 6 else "challenge"
        for policy in POLICIES:
            item = outcomes(r, policy)
            split = item["separate"]
            for name in ("joint", "reversed"):
                item[f"fix_{name}"] = int(split and not item[name])
                item[f"break_{name}"] = int(item[name] and not split)
            group = ["all", r["name"], block, r["condition"]]
            if block == "ordinary":
                group.extend([r["condition"].split("_")[0], "ordinary_"+r["name"]])
            for key in group:
                c = result.setdefault(key, {}).setdefault(policy, Counter())
                c.update(dict(sets=1, **item))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bin", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    root = args.out
    if args.bin and args.data:
        collect(root, args.bin, args.data)
    elif args.bin or args.data:
        parser.error("Supply --bin and --data together to collect")
    check(root)
    trials, sheets = batches(root)
    marks = reviews(root, sheets, args.lock)
    if marks is None:
        return
    rows = list(ledger(trials, marks))
    results = summary(rows)
    for name, body in (("cross.jsonl", "".join(json.dumps(r)+"\n" for r in rows)),
                       ("probes.json", json.dumps(paired_checks(), indent=2)+"\n"),
                       ("summary.json", json.dumps(results, indent=2)+"\n")):
        path = root / name
        if not path.exists():
            with path.open("x") as out:
                out.write(body)
        assert path.read_text() == body
    print(json.dumps(results["all"], indent=2))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Checks require Python without -O")
    main()
