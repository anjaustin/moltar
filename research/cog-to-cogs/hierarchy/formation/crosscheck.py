"""Recount the choice factors with ordinary word sets and sums over excluded words."""
from array import array
from collections import Counter, defaultdict
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from frozen import HERE, ITEM, Training, digest, load
from orders import RESULT, original

# One digit per statistic. Pack columns of the count table into integers
# so summing a list of words adds all the columns at once. Each column's
# grand total stays below RADIX, so there are no carries between columns.
RADIX = 1 << 20
TICKET = RADIX**2


def route(nodes, x):
    n = 1
    while str(n) in nodes:
        field, cut = nodes[str(n)]
        n = n*2+int(x[field] > cut)
    return n


def columns(block, history, counts, tickets):
    # Digits 0,1,2: cardinality, base numerator, ticket mass.
    codes = [1+RADIX*(n+1)+TICKET*t for n, t in zip(counts, tickets, strict=True)]
    column, lookup = 3, {}
    for name, desc in block["partition"].items():
        nodes = desc["nodes"]
        groups = defaultdict(Counter)
        for item in history:
            groups[route(nodes, item[1:9])][item[9]] += 1
        stats = {}
        for node, c in groups.items():
            for u, value in c.items():
                codes[u] += value << (20*column)
            stats[node] = 20*column, c.total(), len(c)
            column += 1
        lookup[name] = nodes, stats
    return codes, lookup


def record(ledger, name, probabilities, multiple):
    logs = [0]+[-log2(q) for q in probabilities]
    for k, hi, lo in zip(("eligible", "membership", "count", "identity"), logs[1:], logs[:-1], strict=True):
        ledger[name][k].append(hi-lo)
    if multiple:
        ledger[name]["positive_multiple"].append(logs[-1]-logs[-2])


def verify(b, folder, receipt, paired=None):
    result, expected = original(folder), load(receipt)
    assert expected["original"] == RESULT and expected["reader"] == digest(HERE/"choice.py")
    data = Training(b)
    assert max(result["cases"]+len(data.words), data.stats["tickets"]) < RADIX
    cases = iter(ITEM.iter_unpack((folder/"cases.bin").read_bytes()))
    commits = data.commitments()
    counts, tickets = [0]*len(data.words), [0]*len(data.words)
    known, previous, visits, nonempty = set(), defaultdict(set), Counter(), 0
    history = []
    ledger = {s: defaultdict(lambda: defaultdict(lambda: array("d"))) for s in expected["cases"]}
    clocks, halves, slopes = (defaultdict(lambda: array("d")) for _ in range(3))
    for block in result["blocks"]:
        codes, lookup = columns(block, history, counts, tickets)
        by_count, subtotal = defaultdict(set), Counter()
        for u in known:
            by_count[counts[u]].add(u)
            subtotal[counts[u]] += codes[u]
        total = subtotal.total()
        new = []
        for i in range(block["after"], block["through"]):
            row, used, last = data.rows[i], set(), 0
            for y in row:
                _, r, length, mass, _, _, yes, no, now, later = next(commits)
                if mass and y in known and y not in used and y not in previous[last]:
                    item = next(cases)
                    assert item[0] == i+1 and item[9] == y and item[11] == len(known)
                    new.append(item)
                    blocked = previous[last] | used
                    proposal = {u for u in data.rows[r] if u not in blocked
                                and visits[u].bit_length() < nonempty.bit_length()}
                    hit = y in proposal
                    assert hit == (item[10] == 4) and len(proposal) == length
                    bucket = by_count[counts[y]]
                    eligible = total-sum(map(codes.__getitem__, blocked))
                    group = sum(map(codes.__getitem__, proposal))
                    assert group // TICKET % RADIX == mass
                    same = sum(map(codes.__getitem__, proposal & bucket))
                    if not hit:
                        group = eligible-group
                        same = subtotal[counts[y]]-sum(map(codes.__getitem__, blocked & bucket))-same
                    sets = eligible, group, same, codes[y]
                    side = "inside" if hit else "outside"
                    out = ledger[side]
                    multiple = counts[y] and same % RADIX > 1
                    reference = [(s // TICKET % RADIX)/(total // TICKET % RADIX) for s in sets]
                    record(out, "tickets", reference, multiple)
                    if paired:
                        prob = (yes+1)/(yes+no+2) * ((now+1)/(now+later+2))
                        shared = (yes+1.75)/(yes+no+2) * ((now+1)/(now+later+1.75))
                        offered = mass/(eligible // TICKET % RADIX)
                        original_gate = prob if yes+no and now+later else offered
                        for key, rate in (("set", original_gate), ("prior", prob), ("hierarchy", shared)):
                            if offered == 1:
                                rate = 1
                            clocks[key].append(-log2(rate if hit else 1-rate))
                        ticket = reference[-1]/reference[1]
                    base = [(s // RADIX % RADIX)/(len(history)+len(known)) for s in sets]
                    for name, (nodes, stats) in lookup.items():
                        q = base
                        if stats:
                            shift, n, d = stats[route(nodes, item[1:9])]
                            q = [((s >> shift) % RADIX+d*p)/(n+d) for s, p in zip(sets, base, strict=True)]
                        record(out, name, q, multiple)
                        if paired:
                            word = q[-1]/q[1]
                            halves[side, name].append(log2(0.5+0.5*word/ticket))
                            slopes[side, name].append((word-ticket)/ticket)
                if y in known:
                    used.add(y)
                last = y
            next(commits)
            visits.update(set(row))
            nonempty += bool(row)
            for x, y in zip([0]+row, row):
                if y not in previous[x]:
                    previous[x].add(y)
                    tickets[y] += 1
                    codes[y] += TICKET
                    change = TICKET if y in known else codes[y]
                    known.add(y)
                    by_count[counts[y]].add(y)
                    subtotal[counts[y]] += change
                    total += change
        assert len(new) == block["scored"]
        history.extend(new)
        for item in new:
            counts[item[9]] += 1
    assert next(cases, None) is next(commits, None) is None
    assert sum(tickets) == data.stats["tickets"] and sum(counts) == result["cases"]
    errors = []
    for side, rows in ledger.items():
        for name, entries in rows.items():
            assert len(entries["identity"]) == expected["cases"][side]["cases"]
            assert len(entries["positive_multiple"]) == expected["cases"][side]["positive_multiple"]
            for k, values in entries.items():
                errors.append(abs(fsum(values)-expected["bits"][side][name][k]))
    assert len(errors) == 50 and max(errors) < 1e-8
    print(len(errors), "loss totals; largest difference:", max(errors), "bits", digest(receipt))
    if paired:
        ref = load(paired)
        assert ref["choice"] == digest(receipt) and ref["reader"] == digest(HERE/"separate.py")
        errors = [abs(fsum(values)-ref["clock_bits"][key]) for key, values in clocks.items()]
        for (side, name), values in halves.items():
            recorded = ref["mixtures"][side][name]
            errors.append(abs(fsum(values)-recorded["half_saved"]))
            lo, hi = recorded["scaled_slope"]
            observed = fsum(slopes[side, name])
            assert (observed > 0 and lo > 0) or (observed < 0 and hi < 0)
            assert abs(observed-lo/ref["slope_scale"]) < 1e-8
        assert len(errors) == 11 and max(errors) < 1e-8
        print("Three clocks, eight mixture gains and slope signs; largest bit difference:",
              max(errors), digest(paired))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 5):
        sys.exit("python -IB crosscheck.py BUILD_ROOT OUTPUT_DIR CHOICE_RECEIPT [SEPARATION_RECEIPT]")
    verify(*map(Path, sys.argv[1:]))
