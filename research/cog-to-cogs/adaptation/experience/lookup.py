"""Reconstruct the *retrospective* 1,536-request access comparison. No teaching."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design
from design import e


def check(query, body):
    """Approximate co-location, deliberately preserving the old hash collisions."""
    fields = [e.presence(line) for line in body.split(".") if line.strip()]
    support = {t for t in e.CLOCK.findall(body) if any(
        field | e.presence(t) | e.presence(query) == field for field in fields)}
    return ("UNKNOWN" if not support else "CONFLICT" if len(support) > 1 else support.pop())


def replay():
    design.history()
    import evaluate_access as a
    import replication as r
    result = {}
    for name, mod, folder in (("initial", a.d, a.RECORDS), ("replication", r, r.RECORDS)):
        boards, questions, _ = mod.panels()
        obs = a.f.read(folder/"score.jsonl")
        assert obs["freeze"] == mod.locked() and obs["base"] == e.BASE
        matrices = a.matrices(boards, questions, obs["scores"])
        replies = a.decisions(boards, matrices)
        index = {(z["block"], z["kind"], z["side"], z["style"]):i for i,z in enumerate(boards)}
        totals = {}
        for i, z in enumerate(boards):
            if z["style"] != "prose":
                continue
            body = a.d.render(z["facts"], "prose")[0]
            views = [index[z["block"], z["kind"], z["side"], style]
                     for style in ("prose", "board", "messages")]
            assert all(boards[j]["facts"] == z["facts"] for j in views)
            for q in set(z["ids"]):
                one = replies[i]["match"][q]
                three = a.a.common([replies[j]["match"][q] for j in views])
                local = check(q, body)
                direct = e.inspect(q, body)
                methods = dict(single=one, multi=three, check=local,
                               checked=one if one == local else None,
                               multi_checked=three if three == local else None,
                               literal=direct.time or direct.status)
                for method, value in methods.items():
                    c = totals.setdefault(method, Counter())
                    c["right" if value == z["gold"][q] else "withheld" if value is None else "wrong"] += 1
        result[name] = totals
    return result


if __name__ == "__main__":
    print(e.compact(replay()))
