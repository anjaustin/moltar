"""Second pass/fail review of the P0.5 endings, without the previous grades."""
import argparse
import hashlib
import json
from pathlib import Path

from fact_study import HERE, now, reviews, save, sha


def inputs():
    sheets, old, selected = [], {}, {}
    for line in (HERE / "facts.jsonl").read_text().splitlines():
        case = json.loads(line)
        for arm in ("greedy", "verb"):
            answer = case[arm]
            for j, end in enumerate(answer["endings"]):
                if j == len(sheets):
                    sheets.append({})
                text = answer["answer"].encode()[:end["end"]].decode()
                item = dict(question=case["question"], docs=case["docs"], slots=["whole"], answer=text, marks=None)
                key = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
                sheets[j][key] = item
                value = dict(i=case["i"], passed=set(end["marks"]) == {"S"}, approved=end["checked"])
                assert old.setdefault(key, value) == value
                for policy in ("full", "checked"):
                    if j == answer["selected"][policy]:
                        selected[case["i"], arm, policy] = key
    assert len(old) == 196 and len(selected) == 224
    return [dict(sorted(s.items())) for s in sheets], old, selected


def review(root, lock=False):
    binding = {n: sha(HERE / n) for n in ("RED_TEAM.md", "FACTS.md", "facts.jsonl", "reread.py", "fact_study.py")}
    if not root.exists():
        (root / "reviews").mkdir(parents=True, mode=0o700)
        save(root / "freeze.json", dict(utc=now(), sources=binding))
    assert json.loads((root / "freeze.json").read_text())["sources"] == binding
    sheets, old, selected = inputs()
    marks = reviews(root, sheets, lock)
    if marks is None:
        return
    assert set(marks.values()) == {"S", "C"}
    revised = {k: v == "S" for k, v in marks.items()}
    changed = {k: v for k, v in old.items() if v["passed"] != revised[k]}
    results = dict(changed=changed, approvals=sum(v["approved"] for v in old.values()),
                   correct_approvals=sum(v["approved"] and revised[k] for k, v in old.items()))
    for arm in ("greedy", "verb"):
        results[arm] = {p: sum(revised[selected[i, arm, p]] for i in range(56)) for p in ("full", "checked")}
    return results


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Use Python without -O")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lock", action="store_true")
    args = parser.parse_args()
    result = review(args.out, args.lock)
    if result is not None:
        print(json.dumps(result, indent=2))
