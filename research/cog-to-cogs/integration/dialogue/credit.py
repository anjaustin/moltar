"""Audit the new training proposals against all earlier rows, using Python integers."""
from collections import Counter
from pathlib import Path
from struct import iter_unpack
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit import ITEM, build, topic, vocabulary
from verify import Cache, Index


def check(b, out, dest):
    seal = build.check(b, out)
    path = out/"coqa"
    words = vocabulary(path)
    sent = {words.index(w) for w in ".?!"}
    frag = sent | {words.index(w) for w in ",;:"}
    marker = words.index("@A")
    db = Index(len(words))
    commitments = iter_unpack("<10I", (path/"commits.bin").read_bytes())
    cases = ITEM.iter_unpack((path/"cases.bin").read_bytes())
    stats, roles = Counter(), Counter()
    known = 0
    for i, row in enumerate(topic.rows(path/"train.bin"), 1):
        c, pending = Cache(db), []
        sentence, fragment = set(), set()
        start = row.index(marker)+1
        for j, y in enumerate([*row, 0]):
            p = next(commitments)
            members = c.offer(p, True)
            stats["events"] += 1
            if c.novel(y):
                stats["novel"] += 1
                if members:
                    features = [p[3].bit_length(), len(c.seen).bit_length(), c.peak.bit_length()]
                    for scope in (sentence, fragment):
                        shared = scope.intersection(db.rows[c.winner])
                        features.extend((len(scope).bit_length(), sum(map(db.weight, shared)).bit_length()))
                    features.append(len(db.succ[c.x]).bit_length())
                    pending.append((j, set(members), features, p[4], p[5]))
            if y:
                c.append(y)
                for scope, stops in ((sentence, sent), (fragment, frag)):
                    if y in stops:
                        scope.clear()
                    else:
                        scope.add(y)
        # Reconstruct the exclusive first-hit horizon by set intersections.
        for j, members, x, future, now in pending:
            at = next((k for k in range(j, len(row)) if row[k] in members), None)
            between = set(row[j:at])
            band = (0 if at is None else 4 if at == j else 1 if sent & between
                    else 2 if frag & between else 3)
            role = "prefix" if j < start else "opening" if j == start else "later"
            roles[role] += 1
            roles[role+"_immediate"] += band == 4
            assert next(cases) == (i, *x, row[j], band, known)
            stats["offered"] += 1
            stats["future"] += band > 0
            stats["now"] += band == 4
            for index, key, result in ((0, future, band > 0), (1, now, band == 4)):
                if index == 1 and not band:
                    continue
                a, d = db.tables[index].get(key, (0, 0))
                db.tables[index][key] = a+result, d+(not result)
        db.close(row)
        known = max(max(row), known)
    assert next(commitments, None) is next(cases, None) is None
    db.restore(path/"sets.bin", compare=True)
    stats.update(rows=len(db.rows), nonempty=db.nonempty, tickets=sum(db.frequency),
                 future_classes=len(db.tables[0]), now_classes=len(db.tables[1]))
    assert stats == {k: v for k, v in seal["coqa"].items() if k != "train_ns"}
    build.save(dest, dict(training=build.digest(out/"training.json"), reader=build.digest(Path(__file__)),
                          stats=stats, roles=roles))
    print(stats, roles, build.digest(dest))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB credit.py BUILD_ROOT RUN NEW_RECEIPT")
    check(*map(Path, sys.argv[1:]))
