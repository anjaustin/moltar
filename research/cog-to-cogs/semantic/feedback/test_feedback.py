"""Cross-check the feedback bounds using direct truth tables and action lists."""
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, permutations, product
import json
from pathlib import Path
import sys
import unittest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare
import loop

RESULT = json.loads((HERE / "results.json").read_bytes())
WORLDS = tuple(product((0, 1), repeat=8))
LOW = (0, 1, 4, 7)
HIGH = (2, 3, 5, 6)


def decided(world, reads, witness=1):
    """The reverse goal needs a void on both sides or one entirely counted side."""
    groups = LOW, HIGH
    return (all(any(world[i] == witness for i in group if i in reads) for group in groups)
            or any(all(i in reads and world[i] != witness for i in group) for group in groups))


def direct_order(world, witness, stay=False):
    """An independent realization of the chosen rule for the first four reads."""
    positions = [[], []]
    queue = 0
    trace = []
    for _ in range(4):
        seen = positions[queue]
        i = (LOW, HIGH)[queue][len(seen)]
        seen.append(world[i])
        trace.append(i)
        if witness in seen and (not stay or queue == 0):
            queue = 1 - queue
    return tuple(trace)


class Feedback(unittest.TestCase):
    def test_inputs(self):
        for line in (HERE / "inputs.sha256").read_text().splitlines():
            digest, path = line.split()
            self.assertEqual(sha256((HERE / path).read_bytes()).hexdigest(), digest, path)

    def test_all_subsets(self):
        for mask in range(256):
            self.assertEqual(sorted(loop.subsets(mask)), [i for i in range(256) if i | mask == mask])

    def test_global_and_local(self):
        groups = loop.bands(RESULT["g0"]["yards"], 30)
        self.assertEqual(tuple(i for i in range(8) if groups[0] >> i & 1), LOW)
        for goal, second in (("both", 2), ("either", 1)):
            # In both cases 00 counted and the full question is unresolved.
            self.assertIsNone(loop.proof(groups, 1, 1, goal))
            trace = loop.schedule(groups, "01", 9, goal, "local")
            self.assertEqual(trace[2], 1 | (1 << second))
            self.assertIsNone(loop.proof(groups, trace[2], 9 & trace[2], goal))
            self.assertEqual(loop.proof(groups, trace[3], 9 & trace[3], goal),
                             (True, 9) if goal == "both" else (False, 6))

    def test_unseen_evidence_cannot_change_the_next_action(self):
        groups = loop.bands(RESULT["g0"]["yards"], 30)
        for goal in compare.GOALS:
            next_actions = defaultdict(set)
            for w in range(256):
                trace = loop.schedule(groups, "01", w, goal, "local")
                for k in range(8):
                    next_actions[trace[:k+1], w & trace[k]].add(trace[k+1])
            self.assertTrue(all(len(options) == 1 for options in next_actions.values()))

    def test_complete_schedules(self):
        for witness, goal in ((1, "both"), (0, "either")):
            recorded = RESULT["g0"][goal]
            traces = [direct_order(w, witness) for w in WORLDS]
            self.assertEqual(sum(decided(w, p, witness) for w, p in zip(WORLDS, traces)),
                             recorded["local"][4])
            self.assertEqual(sum(decided(w, p, witness) for w in WORLDS for p in traces),
                             recorded["four"]["donor_proved"])
            self.assertEqual(sum(decided(w, direct_order(w, 1-witness), witness) for w in WORLDS),
                             recorded["opposite"][4])
            self.assertEqual(Counter(traces), Counter(direct_order(w, 1-witness) for w in WORLDS))
            # A different tail after an early proof changes the donor baseline.
            padded = [direct_order(w, witness, True) for w in WORLDS]
            self.assertEqual(sum(decided(w, p, witness) for w, p in zip(WORLDS, padded)), 192)
            self.assertEqual(sum(decided(w, p, witness) for w in WORLDS for p in padded), 27648)

    def test_every_fixed_order(self):
        counts = {p: sum(decided(w, p) for w in WORLDS)
                  for n in range(9) for p in combinations(range(8), n)}
        best = [max(c for p, c in counts.items() if len(p) == n) for n in range(9)]
        self.assertEqual(best, RESULT["g0"]["both"]["fixed_max"])
        costs = (sum(256-counts[tuple(sorted(p[:i]))] for i in range(8))
                 for p in permutations(range(8)))
        self.assertEqual(min(costs), RESULT["g0"]["both"]["reads_to_proof"]["fixed_min"])

    def test_timing_ceiling(self):
        # At each permitted time, give the observer the ENTIRE prefix. This
        # upper bound coincides with the single-bit result except at slot 2.
        for label, result in RESULT["messages"].items():
            slots = [] if label == "none" else list(map(int, label))

            @lru_cache(None)
            def complete_prefix(a, b):
                t = len(a) + len(b)
                if (any(a) and any(b)) or any(len(x) == 4 and not any(x) for x in (a, b)):
                    return 2**(8-t)
                if t == 4:
                    return 0
                k = next(s for s in slots + [4] if s > t) - t
                return max(sum(complete_prefix(a + x[:i], b + x[i:])
                               for x in product((0, 1), repeat=k)) for i in range(k+1))

            upper = complete_prefix((), ())
            self.assertEqual(upper, 176 if label == "2" else result["any"])
            self.assertEqual(set(result.values()), {result["any"]})

    def test_one_bit_can_choose_between_only_two_suffixes(self):
        # Directly try all fixed prefixes and every pair of possible follow-ups.
        for t in (1, 2, 3):
            best = 0
            for prefix in combinations(range(8), t):
                options = []
                for suffix in combinations(sorted(set(range(8)) - set(prefix)), 4-t):
                    successes = Counter()
                    for w in WORLDS:
                        successes[tuple(w[i] for i in prefix)] += decided(w, prefix + suffix)
                    options.append(tuple(successes.values()))
                best = max(best, max(sum(map(max, zip(a, b))) for a, b in product(options, repeat=2)))
            self.assertEqual(best, RESULT["messages"][str(t)]["any"])

    def test_wrong_start(self):
        groups = loop.bands(RESULT["g0"]["yards"], 42)
        trace = loop.schedule(groups, "01", 0, "both", "local")
        self.assertIsNone(loop.proof(groups, trace[4], 0, "both"))
        self.assertEqual(loop.proof(groups, 15, 0, "both"), (False, 8))
        self.assertEqual(RESULT["rank_splits"]["7"]["loss"], 16)

    def test_export(self):
        archive = compare.bounds.DEFAULT
        result = compare.analyze(archive if archive.exists() else None)
        data = (json.dumps(result, sort_keys=True, indent=2) + "\n").encode()
        self.assertEqual(data, (HERE / "results.json").read_bytes())


if __name__ == "__main__":
    unittest.main()
