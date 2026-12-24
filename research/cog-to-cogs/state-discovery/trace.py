"""Post-comparison audit of the single signal and periodic counterexample."""
from itertools import product
from hashlib import sha256
from pathlib import Path
import sys
import json

HERE = Path(__file__).resolve().parent
if not __debug__ or not sys.flags.isolated or not sys.flags.no_site:
    sys.exit("Run with python3 -IBS trace.py")
sys.path.insert(0, str(HERE))
for f, expected in json.loads((HERE/"lock.json").read_bytes())["inputs"].items():
    assert sha256((HERE.parents[2]/f).read_bytes()).hexdigest() == expected
from tiles import cell


def proof(arm):
    # With one positive word, every witness ends at that word in one branch.
    # Trace matching suffixes back from each immediate difference instead of
    # looking down at the children of every branch.
    found = set()
    if arm == "silence":
        return found
    for negative in range(511):
        if negative == 255:
            continue
        a, b = 255, negative
        while True:
            found.add(tuple(sorted((a, b), reverse=True)))
            if not a or not b or a % 2 != b % 2 or arm == "cut":
                break
            if arm == "one_cut" and (a, b) == (255, 127):
                break
            a, b = (a-1)//2, (b-1)//2
    return found


def replay(arm, lookup, tally, expected):
    # The first seven layers were all zero. Replay layer eight from the
    # resulting zero difference register using literal simulator observations.
    signals, addr, counter = set(), {}, [0]*9
    for i in reversed(range(511)):
        carry = 1
        for j in range(i):
            children = [int((2*i+k, 2*j+k) in signals) for k in (1, 2)]
            if arm == "cut":
                children = [0, 0]
            if arm == "one_cut" and (i, j) == (127, 63):
                assert children == [1, 0]
                children[0] = 0
            pins = (int(i == 255 and arm != "silence"), int(j == 255 and arm != "silence"),
                    0, *children, 0, 0, carry)
            diff, carry, take = lookup[pins]
            if diff:
                signals.add((i, j))
            if take:
                assert i not in addr
                addr[i] = j
        if carry:
            assert i not in addr
            addr[i] = i
        for k, bit in enumerate(counter):
            counter[k], carry = tally[bit, carry]
        assert not carry
    assert signals == proof(arm) and len(signals) == expected["active_differences"]
    assert sorted(i for i in addr if addr[i] == i) == expected["slots"]
    assert sum(v << i for i, v in enumerate(counter)) == expected["count"]
    state, path = 0, [0]
    for _ in range(8):
        state = addr[2*state+1]
        path.append(state)
    assert int(state == 255 and arm != "silence") == expected["probe"]
    return signals, addr, path


def period_check(assignment, item):
    # A second four-state machine: after three advances any hold resets.
    # Check it reproduces every lesson, then compare the *actual* recorded
    # candidate's transitions via the first compatible observed signatures.
    words = [w for n in range(7) for w in product(range(4), repeat=n)]
    def y(w):
        return int(w.count(assignment) % 4 == 2)
    def other(w):
        s = 0
        for x in w:
            if x == assignment:
                s = (s+1) % 4
            elif s == 3:
                s = 0
        return int(s == 2)
    states = [words[i] for i in item["layers"][5]["slots"]]
    transition = {}
    for h, x in product(states, range(4)):
        q = h+(x,)
        suffixes = [u for u in words if len(q)+len(u) <= 5]
        transition[h, x] = next(t for t in states if len(t) <= len(q) and
                                all(y(t+u) == y(q+u) for u in suffixes))
    errors = []
    for w in words:
        state = ()
        for x in w:
            state = transition[state, x]
        assert y(state) == other(w)
        if y(state) != y(w):
            assert len(w) == 6
            errors.append(dict(word="".join(map(str, w)), truth=y(w), predicted=y(state)))
    assert errors[0]["word"] == item["layers"][5]["first_error"]
    return errors


def main():
    data = (HERE/"results.json").read_bytes()
    assert sha256(data).hexdigest() == "467f2b5b40fbdfc0881e909bafa9a335694fb5c4b1cdf399fee1cd806bd4ae99"
    d = json.loads(data)
    lookup = {v: cell("compare").literal(v) for v in product(range(2), repeat=8)}
    tally = {v: cell("tally").literal(v) for v in product(range(2), repeat=2)}
    runs = {arm: replay(arm, lookup, tally, spec) for arm, spec in d["interventions"].items()}
    correct, original, _ = runs["clean"]
    cut, changed, _ = runs["one_cut"]
    for arm, (pairs, addresses, _) in runs.items():
        receipt = d["interventions"][arm]
        assert len(pairs ^ correct) == receipt["changed_differences"]
        assert sum(addresses[i] != original[i] for i in addresses) == receipt["changed_routes"]
    errors = [period_check(x, d["periodic"]["named"]["period4_port%d" % x]) for x in range(4)]
    assert sum(map(len, errors)) == d["periodic"]["scores"][-1]["heldout_errors"]
    return dict(literal_comparison_inputs=len(lookup), literal_tally_inputs=len(tally),
                paths={k: v[2] for k, v in runs.items()},
                lost_differences=sorted(correct-cut),
                redirects=[(i, original[i], changed[i]) for i in sorted(original)
                           if original[i] != changed[i]], periodic_errors=errors)


if __name__ == "__main__":
    print(json.dumps(main(), indent=2, sort_keys=True))
