"""Which changes in the score against the old winner also win the full contest?"""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_views import HERE, Evidence, openings, ranking, sentences
from score_access import ALL, NORMAL, RESET, sealed
from attention import checkpoint
from prefix import ABSENT, build, digest, load, normalize, replies, save
from recount import model


def margins(b, out):
    parent = load(HERE/"results.json")
    assert sealed(b, out)[1] == parent["receipt"]
    logs = out/"logs"
    focus = checkpoint(logs/"p2-0.model")[-1]
    combined = checkpoint(logs/"p2-15.model")[-1]
    start = {(k >> 56, (k >> 28) % 2**28, k % 2**28): w for k, w in model(logs/"p2-0.model")[1][2]}
    reads = {m: replies(logs/(m+".bin")) for m in (NORMAL, RESET, "fixed", ALL)}
    counts = Counter()
    stats = {k: dict(losses=Counter(), changes=Counter()) for k in ("live", "split", "lexical")}
    shifts = Counter()
    for row in build.dataset(b, "validation"):
        mem, now, last = Evidence(row["story"]), Evidence(row["story"]), ABSENT
        for j, (text, answer) in enumerate(zip(row["questions"], row["answers"]["input_text"], strict=True)):
            q, gold = build.tokens(text), normalize(answer)
            a, z, step, loop = (next(reads[m]) for m in (NORMAL, RESET, "fixed", ALL))
            live, current = mem.prompt(q)[0], now.prompt(q, "reset")[0]
            y, x = a[0], z[0]
            scores = ranking(mem, q, j, last, "original", now, current, live, focus)
            assert y == scores.index(max(scores))
            reduced = [sum(combined.get(k, 0) for k in keys) for keys in sentences(mem, q, j, last, live)]
            good = normalize(a[4][0]) == gold
            lost = not good and normalize(z[4][0]) == gold
            counts["followup_candidates" if j else "first_candidates"] += len(scores)
            counts["lost"] += lost
            if lost:
                counts["live_selector_correct_sentence"] += live == x
                counts["current_selector_correct_sentence"] += current == x
                counts["changed_selector"] += current != live
            for name, report in stats.items():
                new = ranking(mem, q, j, last, name, now, current, live, focus)
                if name == "live":
                    assert new == reduced
                if not j:
                    assert new == scores
                i = new.index(max(new))
                words = [sum(start.get(k, 0) for k in keys) for keys in openings(mem, q, i)]
                pos = words.index(max(words))
                word = mem.lines[i][pos]
                if name == "live":
                    assert step == (i, 0, ABSENT, (pos,), [word])
                if name == "lexical" and i != y:
                    assert i == live and scores[y]-scores[i] in (0, 1, 2)
                    shifts[str(scores[y]-scores[i])] += 1
                correct = normalize(word) == gold
                changes = report["changes"]
                changes["changed_sentence"] += i != y
                changes["changed_reply"] += [word] != a[4]
                changes["exact_gained"] += correct and not good
                changes["exact_lost"] += good and not correct
                if lost:
                    c = report["losses"]
                    change = (new[x]-new[y])-(scores[x]-scores[y])
                    c["margin_improved"] += change > 0
                    c["margin_unchanged"] += change == 0
                    c["margin_worse"] += change < 0
                    if i == x:
                        c["won_all"] += 1
                        assert correct
                    elif (new[x], -x) > (new[y], -y):
                        c["won_pair_only"] += 1
                    else:
                        c["behind_original"] += 1
                    c["recovered"] += correct
                    c["another_correct_sentence"] += correct and i != x
                    if name == "live":
                        c["only_after_feedback"] += not correct and normalize(loop[4][0]) == gold
            last = y
            mem.reply(a[4])
    assert all(next(f, None) is None for f in reads.values())
    assert counts["lost"] == 34
    assert all(parent["results"]["fixed"]["change"][k] == n for k, n in stats["live"]["changes"].items())
    for report in stats.values():
        c = report["losses"]
        assert c["won_all"]+c["won_pair_only"]+c["behind_original"] == counts["lost"]
        assert c["margin_improved"]+c["margin_unchanged"]+c["margin_worse"] == counts["lost"]
    return dict(parent=digest(HERE/"results.json"), counts=counts, fixed=stats, lexical_deficit=shifts,
                sources=build.sources([Path(__file__), HERE/"score_views.py"]))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB margins.py BUILD_ROOT CAPTURE NEW_JSON")
    root, folder, dest = [Path(p).resolve() for p in sys.argv[1:]]
    result = margins(root, folder)
    save(dest, result)
    print(result["counts"], result["fixed"], result["lexical_deficit"], digest(dest))
