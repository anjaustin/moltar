"""Verify the timing message by directly normalizing the words of each offered set."""
from collections import Counter, defaultdict
from math import fsum, log2
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interaction import HERE, PLAN, PREVIOUS, digest, inputs, load
from frozen import ITEM


def group(tree, key):
    node = "1"
    while node in tree:
        i, cut = tree[node]
        node = str(2*int(node)+int(key[i] > cut))
    return node


def selected(data, run, folder):
    logbook = data.commitments()
    cases = iter(ITEM.iter_unpack((folder/"cases.bin").read_bytes()))
    known, pairs, visits = set(), defaultdict(set), Counter()
    frequency = [0]*len(data.words)
    nonempty = tickets = 0
    history, counts = [], Counter()
    for block in run["blocks"]:
        tree = block["partition"]["broad"]["nodes"]
        words = defaultdict(Counter)
        for x, y in history:
            words[group(tree, x)][y] += 1
        new = []
        for i in range(block["after"], block["through"]):
            row, used, last = data.rows[i], set(), 0
            for y in row:
                _, r, size, mass, _, _, yes, no, now, later = next(logbook)
                if mass and y in known and y not in used and y not in pairs[last]:
                    item = next(cases)
                    assert (i+1, y, len(known)) == (item[0], item[9], item[11])
                    x = item[1:9]
                    new.append((x, y))
                    # Every eligible y is unused and absent from the successor set.
                    hit = y in data.rows[r] and visits[y].bit_length() < nonempty.bit_length()
                    assert hit == (item[10] == 4)
                    if hit:
                        excluded = pairs[last] | used
                        offered = {w for w in data.rows[r] if w not in excluded
                                   and visits[w].bit_length() < nonempty.bit_length()}
                        assert len(offered) == size and sum(frequency[w] for w in offered) == mass
                        available = tickets-sum(frequency[w] for w in excluded)
                        u = mass/available
                        g = (yes+1)/(yes+no+2) * ((now+1)/(now+later+2)) if yes+no and now+later else u
                        local = words[group(tree, x)]
                        scale = (len(local) or 1)/(len(history)+len(known))
                        weights = {w: local[w]+scale*(counts[w]+1) for w in offered}
                        norm = fsum(weights.values())
                        share = (1+g-u)/2
                        assert abs(fsum((1-share)*frequency[w]/mass+share*v/norm
                                        for w, v in weights.items())-1) < 1e-12
                        yield share, frequency[y]/mass, weights[y]/norm
                used.add(y)
                last = y
            next(logbook)
            known.update(row)
            visits.update(set(row))
            nonempty += bool(row)
            for x, y in zip([0]+row, row):
                if y not in pairs[x]:
                    pairs[x].add(y)
                    frequency[y] += 1
                    tickets += 1
        assert len(new) == block["scored"]
        history.extend(new)
        counts.update(y for _, y in new)
    assert next(cases, None) is None and next(logbook, None) is None
    assert tickets == data.stats["tickets"] and len(history) == run["cases"]


def verify(root, folder, receipt):
    data, run, _ = inputs(root, folder)
    ref = load(receipt)
    assert ref["reader"] == digest(HERE/"interaction.py")
    assert ref["parent"] == PREVIOUS and ref["plan"] == PLAN
    records = list(selected(data, run, folder))
    assert len(records) == data.stats["now"] == sum(ref["hits"].values())
    # Only observed members can have any change in loss.
    def cost(share):
        return fsum(-log2((1-share(a))*t+share(a)*b) for a, t, b in records)

    fixed = cost(lambda a: 0.5)
    baseline = cost(lambda a: 0)
    errors = [abs((baseline-fixed)-(ref["original_bits"]-ref["half_bits"]))]
    for name, share in (("linked", lambda a: a), ("reversed", lambda a: 1-a)):
        mean = fsum(share(a) for a, _, _ in records)/len(records)
        recorded = ref[name]
        assert abs(mean-recorded["mean_share"]) < 1e-14
        actual, constant = cost(share), cost(lambda a: mean)
        errors.extend([abs((fixed-actual)-recorded["saved_vs_half"]),
                       abs((baseline-actual)-recorded["saved_vs_original"]),
                       abs((constant-actual)-recorded["saved_vs_mean"]),
                       abs((constant-fixed)-(recorded["mean_bits"]-ref["half_bits"])),
                       abs((actual-fixed)-(recorded["bits"]-ref["half_bits"]))])
    assert max(errors) < 1e-8
    slope = fsum((2*a-1)*(b-t)/(b+t) for a, t, b in records)
    d = ref["derivative"]
    assert abs(slope-d["lower"]/d["scale"]) < 1e-9
    print(len(records), "normalized sets; largest loss difference:", max(errors), "bits", digest(receipt))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 4:
        sys.exit("python -IB recount.py BUILD_ROOT FORMATION_DIR RECEIPT")
    verify(*map(Path, sys.argv[1:]))
