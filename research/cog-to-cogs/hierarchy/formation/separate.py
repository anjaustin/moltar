"""Cross immediate forecasts and conditional word weights on the sealed proposals."""
from array import array
from collections import Counter, defaultdict
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from choice import Past, Weights, groups
from frozen import HERE, Training, digest, load, parent, save
from orders import RESULT, original
from partition import by_row, leaf

CHOICE = "0ebbe9a146c55299019b06f5fa7082c2209736f60edab583837895682a1a1887"
PLAN = "d916d88d655dd23e59b717b01e68b302b58aa8bc3931b770349fb5dad395cd5a"
SCALE = 1 << 64
PRIMARY = ("local", "broad")
PAIRS = (PRIMARY, ("broad", "broad"), ("local", "local"), ("set", "tickets"))


def losses():
    return defaultdict(lambda: array("d"))


class Mixture:
    def __init__(self):
        self.lower = self.rounded = 0
        self.gains, self.costs = array("d"), array("d")

    def add(self, word, ticket):
        a, b = word
        c, d = ticket
        # The ratio of the two normalized choice probabilities is u/v.
        u, v = a*d, b*c
        floor, remainder = divmod(SCALE*(u-v), v)
        self.lower += floor
        self.rounded += remainder != 0
        self.gains.append(log2((u+v)/(2*v)))
        self.costs.append(-log2((a/b+c/d)/2))

    @staticmethod
    def summarize(parts, baseline):
        lower = sum(p.lower for p in parts)
        upper = lower+sum(p.rounded for p in parts)
        bits = fsum(v for p in parts for v in p.costs)
        gain = fsum(v for p in parts for v in p.gains)
        assert abs(baseline-bits-gain) < 1e-8
        return dict(half_bits=bits, half_saved=gain, scaled_slope=[lower, upper])


def forecasts(db, entry, tables, now, counts, base, n, x, y, band, pool, stats):
    _, winner, length, mass, _, _, yes, no, hit, later = entry
    proposed = db.proposed(pool, winner)
    assert proposed.bit_count() == length and db.tickets.total(proposed) == mass
    inside = bool(proposed >> y & 1)
    assert inside == (band == 4)
    part = proposed if inside else pool ^ proposed
    total = db.tickets.total(pool)
    trained = bool((yes+no) and (hit+later))
    stats["bypass"] += not trained
    stats["single_part"] += total == mass
    stats["cases"] += 1
    assert 0 < mass <= total
    gates = (yes+1)*(hit+1), (yes+no+2)*(hit+later+2)
    # The set reader gives each binary gate an add-one prior. The timing
    # study has a shared five-outcome prior, in quarter-observation units.
    hierarchy = (4*yes+7)*(4*hit+4), (4*(yes+no)+8)*(4*(hit+later)+7)
    clocks = dict(tickets=(mass, total), prior=gates, hierarchy=hierarchy,
                  set=gates if trained else (mass, total))
    choices = dict(tickets=(db.tickets.total(1 << y), mass if inside else total-mass))
    # Evaluate the side chosen by the outcome. Its complement has its
    # own normalization, since each unit gets positive base probability.
    partition_base = base.total(part)+part.bit_count()
    whole = n+db.known.bit_count()
    for name, (tree, lookup) in tables.items():
        k = leaf(tree, x)
        local, words, size, distinct = lookup[k]
        clocks[name] = now[name][k]+1, size+2
        choices[name] = (whole*words[y]+distinct*(counts[y]+1),
                         whole*local.total(part)+distinct*partition_base)
    for name, (a, b) in clocks.items():
        if mass == total:
            a = b
        clocks[name] = a if inside else b-a, b
    assert all(0 < a <= b for a, b in (*clocks.values(), *choices.values()))
    return "inside" if inside else "outside", clocks, choices


def score(b, folder, result, choice):
    data = Training(b)
    assert data.inputs == parent()["inputs"]
    rows, log = by_row(folder/"cases.bin", len(data.rows)), data.commitments()
    db, history, counts, stats = Past(), [], Counter(), Counter()
    clock_bits, word_bits, combined = losses(), losses(), losses()
    pairs = {k: Counter() for k in PAIRS[1:]}
    blend = {k: defaultdict(Mixture) for k in ("inside", "outside")}
    for block in result["blocks"]:
        tables, base = groups(block, history), Weights(counts)
        now = {name: Counter(leaf(tree, x) for x, _, band in history if band == 4)
               for name, (tree, _) in tables.items()}
        new = []
        for i in range(block["after"], block["through"]):
            prefix = last = 0
            row = data.rows[i]
            pending = iter(next(rows))
            products = {k: [1, 1] for k in PAIRS}
            scored = False
            for y in row:
                entry = next(log)
                bit = 1 << y
                if entry[3] and db.known & bit and not (prefix | db.successors[last]) & bit:
                    x, target, band, v = next(pending)
                    assert target == y and v == db.known.bit_count()
                    pool = db.known & ~(prefix | db.successors[last])
                    side, clocks, words = forecasts(db, entry, tables, now, counts, base, len(history),
                                                   x, y, band, pool, stats)
                    for name, (c, d) in words.items():
                        word_bits[name].append(-log2(c/d))
                        if name != "tickets":
                            blend[side][name].add((c, d), words["tickets"])
                    for timing, (a, den) in clocks.items():
                        clock_bits[timing].append(-log2(a/den))
                        for name, (c, d) in words.items():
                            ac, bd = a*c, den*d
                            key = timing, name
                            combined[key].append(-log2(ac/bd))
                            if key in products:
                                products[key][0] *= ac
                                products[key][1] *= bd
                    scored = True
                    new.append((x, y, band))
                prefix |= bit
                last = y
            next(log)
            assert next(pending, None) is None
            if scored:
                stats["rows"] += 1
                a, b0 = products[PRIMARY]
                for k, tally in pairs.items():
                    c, d = products[k]
                    diff = a*d-c*b0
                    tally["better" if diff > 0 else "worse" if diff < 0 else "tied"] += 1
            db.close(row)
        assert len(new) == block["scored"]
        history.extend(new)
        counts.update(y for _, y, _ in new)
    assert next(rows, None) is None and next(log, None) is None
    assert len(history) == stats["cases"] == result["cases"]
    when = {k: fsum(vals) for k, vals in clock_bits.items()}
    which = {k: fsum(vals) for k, vals in word_bits.items()}
    grid = {k: {j: fsum(combined[k, j]) for j in which} for k in when}
    errors = [abs(grid[k][j]-when[k]-which[j]) for k in when for j in which]
    for name in which:
        observed = fsum(s[name][key] for s in choice["bits"].values() for key in ("identity", "count"))
        errors.append(abs(observed-which[name]))
    if not stats["single_part"]:
        errors.extend(abs(when[k]-v["now"]) for k, v in result["bits"].items())
        errors.append(abs(when["hierarchy"]-parent()["timing"]["score"]["row_now"]["bits"]))
    errors.append(abs(when["tickets"]-fsum(v["tickets"]["membership"] for v in choice["bits"].values())))
    assert max(errors) < 1e-8
    versus = {}
    for key, tally in pairs.items():
        assert sum(tally.values()) == stats["rows"]
        tally["bits_saved"] = grid[key[0]][key[1]]-grid[PRIMARY[0]][PRIMARY[1]]
        versus["/".join(key)] = tally
    mix = {}
    for side in (*blend, "both"):
        keys = [side] if side in blend else list(blend)
        baseline = fsum(choice["bits"][k]["tickets"][m] for k in keys for m in ("count", "identity"))
        mix[side] = {name: Mixture.summarize([blend[k][name] for k in keys], baseline)
                     for name in result["bits"]}
    return dict(stats=stats, clock_bits=when, choice_bits=which, combined_bits=grid,
                local_broad_vs=versus, mixtures=mix, slope_scale=SCALE, max_error=max(errors))


def main(b, folder, output):
    assert digest(HERE/"SEPARATION.md") == PLAN and digest(HERE/"choice.json") == CHOICE
    result, choice = original(folder), load(HERE/"choice.json")
    assert choice["reader"] == digest(HERE/"choice.py") and choice["original"] == RESULT
    scores = score(b, folder, result, choice)
    save(output, dict(reader=digest(Path(__file__)), original=RESULT, choice=CHOICE, plan=PLAN, **scores))
    print(scores["stats"], scores["local_broad_vs"], scores["max_error"], digest(output))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB separate.py BUILD_ROOT OUTPUT_DIR NEW_RECEIPT")
    main(*map(Path, sys.argv[1:]))
