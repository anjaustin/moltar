"""Check one message from set timing to word choice with the frozen training records."""
from collections import Counter, defaultdict
from math import fsum, log1p, log, log2
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
FORMATION = HERE.parent/"hierarchy/formation"
sys.path.insert(0, str(FORMATION))
from separate import (CHOICE, Past, Training, Weights, by_row, digest, forecasts,
                      groups, leaf, load, original, parent, save)

PLAN = "86d5904f603eec235c0aed6c938880fc1cc58aa775e3c6e00a1aeab21a31589c"
PREVIOUS = "02e849537bc3818607e64fbed3becb296a11e5d9ccb141a444240a1ee6890d01"
SCALE = 1 << 64


def inputs(root, folder):
    assert digest(HERE/"PLAN.md") == PLAN and digest(FORMATION/"separation.json") == PREVIOUS
    old = load(FORMATION/"separation.json")
    assert old["reader"] == digest(FORMATION/"separate.py")
    assert old["choice"] == CHOICE == digest(FORMATION/"choice.json")
    choice = load(FORMATION/"choice.json")
    assert digest(FORMATION/"choice.py") == choice["reader"]
    assert digest(FORMATION/"orders.py") == choice["orders"]
    data = Training(root)
    assert data.inputs == parent()["inputs"]
    return data, original(folder), old


def observations(data, result, folder, stats):
    rows, logbook = by_row(folder/"cases.bin", len(data.rows)), data.commitments()
    db, history, counts = Past(), [], Counter()
    for block in result["blocks"]:
        assert len(history) == block["earlier_cases"]
        tables = groups(block, history)
        now = {name: Counter(leaf(tree, x) for x, _, band in history if band == 4)
               for name, (tree, _) in tables.items()}
        base, pending = Weights(counts), []
        for i in range(block["after"], block["through"]):
            row, cases = data.rows[i], iter(next(rows))
            used = last = 0
            for y in row:
                entry = next(logbook)
                bit = 1 << y
                if entry[3] and db.known & bit and not (used | db.successors[last]) & bit:
                    x, target, band, v = next(cases)
                    assert target == y and v == db.known.bit_count()
                    pool = db.known & ~(used | db.successors[last])
                    side, clocks, words = forecasts(db, entry, tables, now, counts, base, len(history),
                                                   x, y, band, pool, stats)
                    yield i, side, clocks, words
                    pending.append((x, y, band))
                used |= bit
                last = y
            next(logbook)
            assert next(cases, None) is None
            db.close(row)
        assert len(pending) == block["scored"]
        history.extend(pending)
        counts.update(y for _, y, _ in pending)
    assert next(rows, None) is None and next(logbook, None) is None


def compare(root, folder, output):
    data, result, old = inputs(root, folder)
    stats, original_bits, half_bits = Counter(), [], []
    hits, directions = [], Counter()
    rows = defaultdict(lambda: [1, 1, 1])  # common denominator, linked and reversed numerators
    lower = rounding = 0
    for i, side, clocks, words in observations(data, result, folder, stats):
        g, gd = clocks["set"]
        u, ud = clocks["tickets"]
        t, td = words["tickets"]
        original_bits.append(-log2((g*t)/(gd*td)))
        product = rows[i]
        # The earlier reader returns the probability of the observed
        # side. For a nonmember the movement of S has the opposite sign.
        z = g*ud-u*gd
        movement = z if side == "inside" else -z
        key = "raised" if movement > 0 else "lowered" if movement < 0 else "unchanged"
        directions[key] += 1
        if side == "outside":
            half_bits.append(original_bits[-1])
            continue
        b, bd = words["broad"]
        d, dd = b*td-t*bd, b*td+t*bd
        half_bits.append(-log2((g*dd)/(2*gd*td*bd)))
        num, den = z*d, gd*ud*dd
        assert -den < num < den
        hits.append((key, z/(gd*ud), d/dd, num/den))
        floor, remainder = divmod(num*SCALE, den)
        lower += floor
        rounding += remainder != 0
        product[0] *= den
        product[1] *= den+num
        product[2] *= den-num
    stats["rows"] = len(rows)
    assert stats == old["stats"] and len(hits) == data.stats["now"]
    original_cost, half = fsum(original_bits), fsum(half_bits)
    assert abs(original_cost-old["combined_bits"]["set"]["tickets"]) < 1e-8
    assert abs(original_cost-half-old["mixtures"]["inside"]["broad"]["half_saved"]) < 1e-8
    mean = fsum(z for _, z, _, _ in hits)/len(hits)
    variants = {}
    for name, index, sign in (("linked", 1, 1), ("reversed", 2, -1)):
        # Reverse the constant control as well as the individual messages.
        constant = fsum(log1p(sign*mean*d) for _, _, d, _ in hits)/log(2)
        pairs = Counter("better" if v[index] > v[0] else "worse" if v[index] < v[0] else "tied"
                        for v in rows.values())
        gains = {key: fsum(log1p(sign*x) for k, _, _, x in hits if k == key)/log(2)
                 for key in directions}
        gain = fsum(gains.values())
        variants[name] = dict(bits=half-gain, mean_share=(1+sign*mean)/2, mean_bits=half-constant,
                              saved_vs_half=gain, saved_vs_mean=gain-constant,
                              saved_vs_original=original_cost-half+gain, contributions=gains, rows=pairs)
    info = dict(plan=PLAN, parent=PREVIOUS, reader=digest(Path(__file__)), stats=stats,
                decisions=directions, hits=Counter(k for k, *_ in hits), original_bits=original_cost,
                half_bits=half,
                derivative=dict(scale=SCALE, lower=lower, upper=lower+rounding), **variants)
    save(output, info)
    print(info, digest(output))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB interaction.py BUILD_ROOT FORMATION_DIR NEW_RECEIPT")
    compare(*map(Path, sys.argv[1:]))
