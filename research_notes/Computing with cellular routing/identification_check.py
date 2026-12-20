"""Independent finite certificates. From the repository root:
python3 -B -I -S 'research_notes/Computing with cellular routing/identification_check.py'
"""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import sys

if not __debug__:
    raise SystemExit("Run without -O or -OO: the certificates use assertions.")
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/ca_routing"))
from fabric import gate

S = tuple(range(512))
MIX = "0123EDF"
H = "23E2F23FEF3FEFFEFF"
# One representative per class in two closed subsets, checked below.
K = (0, 2, 4, 13, 16, 18, 20, 22, 32, 36, 45, 48, 50, 54, 66, 69, 128, 132, 144, 160, 176)
K4 = (0, 1, 2, 8, 9, 13, 15, 16, 18, 22, 31, 32, 41, 47, 50, 65, 71, 128, 143, 199)
frames = [(a, gate(i & 1, i >> 1, late_b=t))
          for t, names in [(4, "E123"), (5, "0123"), (6, "DF23")]
          for i, a in enumerate(names)]
Y, T = {}, {}


def path(word, starts):
    rows = [starts]
    for a in word:
        rows.append(tuple(T[a][s] for s in rows[-1]))
    return rows


def measure():
    assert len({f.inputs for _, f in frames}) == 8
    for a, f in frames:
        assert len(f.inputs) == 12 and f.probes == ((6, 8),)
        results = [f.run(s) for s in S]  # Raises on illegal injection or incomplete drain.
        y, t = tuple(r.answer for r in results), tuple(r.state for r in results)
        assert Y.setdefault(a, y) == y and T.setdefault(a, t) == t
        assert set(y) == {0, 1} and set(t) == set(S)
        assert all(y[s] == y[s ^ 256] and t[s ^ 256] == t[s] ^ 256 for s in S)
    assert len({(Y[a], T[a]) for a in MIX}) == 7
    assert all(T[a] == S for a in "0123") and T["D"] == T["F"]
    assert Y["E"] == Y["D"] == Y["0"] and Y["F"] == Y["1"]
    assert all(path(a*4, S)[-1] == S for a in "EDF")
    assert {i for a in MIX for s in S for i in range(9) if (s ^ T[a][s]) >> i & 1} == {4, 5, 7, 8}


def reference(keys, counts, blank):
    # All possible last-bit columns through length three, by prepending letters.
    tests = {Y[a] for a in keys}
    for depth, target in enumerate(counts, 1):
        if depth > 1:
            tests |= {tuple(c[s] for s in T[a]) for a in keys for c in tests}
        first = {}
        label = tuple(first.setdefault(row, i) for i, row in enumerate(zip(*tests)))
        assert len(first) == target
        if "E" in keys:
            assert (label[0] == label[15]) == (depth < 3)
    # A single-valued model proves closure under every continuation.
    model = {}
    for s in S:
        for a in keys:
            result = Y[a][s], label[T[a][s]]
            assert model.setdefault((label[s], a), result) == result
    reps = tuple(sorted(set(label)))
    assert all({model[r, a][1] for r in reps} == set(reps) for a in keys)
    orbit = {0}
    while True:
        more = {T[a][s] for s in orbit for a in keys} - orbit
        if not more:
            break
        orbit.update(more)
    tables = {sum(Y[a][s] << i for i, a in enumerate("0123")) for s in orbit}
    assert (len(orbit), len(tables), len({label[s] for s in orbit})) == blank
    print(keys, "classes", counts, "blank", blank, sorted(tables))
    return label, reps, model


def trace(s, word):
    bits = ""
    for a in word:
        bits += str(Y[a][s])
        s = T[a][s]
    return bits, s


def witness(keys, label, word, length, returns):
    assert set(word) <= set(keys) and len(word) == length
    decode, encode = {}, {}
    raw = observable = 0
    for s in S:
        bits, end = trace(s, word)
        assert decode.setdefault(bits, label[s]) == label[s]
        assert encode.setdefault(label[s], bits) == bits
        raw += end == s
        observable += label[end] == label[s]
    assert (raw, observable) == returns
    print(length, word, "codes", len(decode), "raw/class returns", raw, observable)
    return decode


def closed_subset(keys, label, subset, reads):
    assert len(set(subset)) == len(subset) == (21 if keys == MIX else 20)
    assert all(label[s] == s for s in subset)
    for a in keys:
        assert {label[T[a][s]] for s in subset} == set(subset)
        assert a in reads or all(Y[a][s] == 0 for s in subset)


def columns(word, starts, reads):
    return {tuple(Y[a][s] for s in row) for row in path(word, starts) for a in reads}


def distinct(cols):
    return len(set(zip(*cols)))


def best(cols, n):
    # Repeating a column adds no distinctions; padding with new ones cannot hurt.
    assert len(cols) >= n
    return max(distinct(choice) for choice in combinations(cols, n))


def raw_lower_bound():
    # The other generator fixes every point of each of these 4-cycles.
    for a, b, cycle in [("E", "D", (4, 52, 420, 148)), ("D", "E", (13, 45, 269, 301))]:
        assert tuple(T[a][s] for s in cycle) == cycle[1:] + cycle[:1]
        assert all(T[b][s] == s for s in cycle)
    survivors = {}
    for n in (0, 4, 8, 12):
        hist = Counter()
        for letters in product("ED", repeat=n):
            w = "".join(letters)
            if w.count("E") % 4 or any(w[i:] + w[:i] < w for i in range(n)):
                continue  # Cyclic rotation preserves a restoring identifier.
            if path(w, S)[-1] != S:
                continue
            cols = columns(w, K, "23")
            hist[distinct(cols)] += 1
            if distinct(cols) == len(K):
                assert n == 12
                survivors[w] = len(cols), best(cols, 5)
        print("raw identity up to rotation", n, "moves, classes distinguished on K:", dict(hist))
    assert survivors == {"DDEDDEDDEDDE": (16, 20), "DDDDEDDEEDDE": (14, 20),
                         "DDDDEDDDDEEE": (12, 20)}
    print("12 moves: (columns, best with five)", survivors)


def fixed_lower_bounds(reps):
    # Slot 4: even unrestricted E phases give only 18 codes on K4 with five reads.
    assert distinct(columns("E", S, "E123")) == 43
    assert best(columns("EEE", K4, "123"), 5) == 18
    assert best(columns("EE", K4, "123"), 6) == 19
    # Mixed: a shorter movement path is included in some length-four path.
    assert max(distinct(columns(w, reps, "0123")) for w in product("ED", repeat=4)) == 71
    # Exactly five moves + five informative reads. Keep actual test positions.
    candidates, complete = [], 0
    for w in product("ED", repeat=5):
        if distinct(columns(w, reps, "0123")) < 72:
            continue
        complete += 1
        rows = path(w, K)
        tests = {(i, a): tuple(Y[a][s] for s in row)
                 for i, row in enumerate(rows) for a in "23"}
        for choice in combinations(tests, 5):
            if distinct([tests[x] for x in choice]) == 21:
                candidates.append(("".join(w), choice))
    assert complete == 6 and candidates == [("EDEDE", ((0, "2"), (2, "2"), (2, "3"),
                                                      (4, "3"), (5, "3")))]
    w, chosen = candidates[0]
    for x, y in product("DF", repeat=2):
        moves = iter((x, y))
        actual = "".join(next(moves) if a == "D" else a for a in w)
        word = "".join("".join(a for j, a in chosen if i == j) + k
                       for i, k in enumerate(list(actual) + [""]))
        codes = {trace(s, word)[0] for s in reps}
        assert len(codes) < 72
        print("ten-frame candidate", word, len(codes))


def adaptive(keys, label, reps, model, depth, expected):
    # Keep the initial labels. A prefix acts as a permutation on their positions.
    @lru_cache(None)
    def options(order):
        return [(a, tuple(model[c, a][1] for c in order),
                 sum(model[c, a][0] << i for i, c in enumerate(order))) for a in keys]

    def splits(node):
        order, mask = node
        for a, nxt, ones in options(order):
            yield a, ((nxt, mask & ~ones), (nxt, mask & ones))

    def unresolved(node):
        m = node[1]
        return m & (m-1) != 0

    root = reps, (1 << len(reps)) - 1
    layers = [{root}]
    for left in range(depth, 0, -1):
        following = set()
        for node in layers[-1]:
            for _, children in splits(node):
                if all(bin(m).count("1") <= 2**(left-1) for _, m in children):
                    following.update(c for c in children if unresolved(c))
        layers.append(following)
    assert not layers[-1]
    # Work backwards. Leaves hold initial class names; None is an impossible answer.
    win = {}

    def subtree(child):
        if unresolved(child):
            return win[child]
        mask = child[1]
        return reps[mask.bit_length()-1] if mask else None

    for layer in reversed(layers[:-1]):
        parents = {}
        for node in layer:
            for a, children in splits(node):
                if all(not unresolved(c) or c in win for c in children):
                    parents[node] = (a, subtree(children[0]), subtree(children[1]))
                    break
        win = parents
    assert (root in win) == expected
    if expected:
        for start in S:
            tree, s, used = win[root], start, 0
            while isinstance(tree, tuple):
                a = tree[0]
                tree, s = tree[1+Y[a][s]], T[a][s]
                used += 1
            assert tree == label[start] and used <= depth
    print("adaptive", depth, expected, "layer sizes", list(map(len, layers)))


def blind_trial(ask, challenge, probe, decode, model):
    initial = decode[ask(probe)]
    a, frame = challenge
    bit, destination = model[initial, a]  # Committed before sending the challenge.
    assert ask([frame]) == str(bit)
    assert decode[ask(probe)] == destination
    if a in "EDF":
        ask([frame]*3)
    return initial


def trials(label, decode, model):
    probe = [dict(frames)[a] for a in H]

    def ask(sequence):
        nonlocal state
        bits = ""
        for frame in sequence:
            r = frame.run(state)
            state = r.state
            bits += str(r.answer)
        return bits

    for start in S:
        state = start
        for challenge in frames:
            found = blind_trial(ask, challenge, probe, decode, model)
            assert found == label[start] and state == start  # Verifier only.
    print("blind trials:", len(S)*len(frames), "passed")


def main():
    measure()
    full = (512, 512)
    for keys, counts, blank, d in [("0123", (16, 16, 16), (1, 1, 1), 4),
                                   ("E123", (16, 43, 44), (4, 4, 4), 7),
                                   (MIX, (16, 62, 72), (16, 4, 8), 9)]:
        label, reps, model = reference(keys, counts, blank)
        adaptive(keys, label, reps, model, d-1, False)
        adaptive(keys, label, reps, model, d, True)
        if keys == "0123":
            witness(keys, label, "0123", 4, full)
        elif keys == "E123":
            closed_subset(keys, label, K4, "123")
            witness(keys, label, "123E123E1", 9, (320, 384))
            witness(keys, label, "123E1E3E2E", 10, full)
            witness(keys, label, "123E123E123EE", 13, full)
        else:
            closed_subset(keys, label, K, "23")
            assert max(Counter(label).values()) == 62 and label[2] == label[5]
            assert all((Y[a][s], T[a][s]) == (0, s) for a in MIX for s in (2, 5))
            assert [trace(s, "EE2") for s in (0, 15)] == [("001", 416), ("000", 431)]
            assert trace(0, "DD") == ("00", 256) and label[0] == label[256]
            assert all(label[T["D"][T["D"][s]]] == label[s] for s in S)
            raw_lower_bound()
            fixed_lower_bounds(reps)
            witness(keys, label, "23EEF23E2F3", 11, (264, 320))
            long_word = "RE RD RDDD E REE D RE REEE DDD".replace(" ", "").replace("R", "123")
            witness(keys, label, long_word, 34, full)
            witness(keys, label, H[:-2], 16, (448, 512))
            decode = witness(keys, label, H, 18, full)
            trials(label, decode, model)


if __name__ == "__main__":
    main()
