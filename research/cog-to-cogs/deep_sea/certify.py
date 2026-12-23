"""Local truth tables, literal circuits, and exhaustive small deterministic seas."""
from itertools import product
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from shoal import Fabric, Layout, MODES, INPUT, OR, Program, disjunction, pins
from learn import simulate
from transfer import descendants


def or_table():
    links = []
    tick, site = disjunction(links, (0, 0), (0, 1), 2)
    for drive, sink in product(range(4), range(2)):
        program = Program((INPUT, INPUT, OR), (drive, 0, 0, 0), links).check()
        history = simulate(program, sink << site)
        assert history[tick].active >> site & 1 == int(drive != 0)
        assert not history[-1].bits & (7 << 2)
    return 8


def literal(layout, word, packed, pixel, flags):
    """Full clocks under the archive's unmodified, one-site-at-a-time simulator."""
    history = simulate(layout.frame(pixel, flags), word)
    taps = packed.clock(0 if pixel is None else 1 << pixel, flags)
    word = history[-1].bits
    t, a = layout.action
    _, b = layout.reply
    observed = (history[t].active >> a & 1) | ((history[t].active >> b & 1) << 2)
    for j in range(layout.count):
        start = 6*j
        observed |= ((history[1].active >> (start+3)) & 1) << 1
        observed |= ((history[t+6].active >> start) & 1) << 3
        observed |= ((history[t+8].active >> (start+2)) & 1) << 4
        for pair in (packed.button, packed.closed, packed.pending):
            assert (word >> start & 3) == (pair.left >> j & 1) | ((pair.right >> j & 1) << 1)
            start += 2
    assert taps == observed
    for offset in range(6*layout.count+3, layout.sites, 4):
        assert word >> offset & 7 == 0
    return word


def networks():
    frames = 0
    for mode in MODES:
        layout = Layout(2, mode)
        layout.frame(0, 7).check()
        for word, pixel, flags in product(range(64), (0, 1, None), (0, 7)):
            packed = Fabric(2, mode)
            for i, pair in enumerate((packed.button, packed.closed, packed.pending)):
                pair.left = word >> (2*i) & 1
                pair.right = word >> (2*i+1) & 1
            literal(layout, word, packed, pixel, flags)
            frames += 1
        # Deliberately exercise the same chooser, a different reporter,
        # saturation, and terminal reset. Never reset the physical fields.
        for n in (2, 10):
            layout, packed, word = Layout(n, mode), Fabric(n, mode), 0
            layout.frame(n*n-1, 7).check()
            for end in (0., -0.01/n, 1-0.01/n, 0.):
                for pixel, flags in ((0, 0), (n*n-1, 4|2), (None, pins(end, True))):
                    word = literal(layout, word, packed, pixel, flags)
                    frames += 1
    return frames


def small(n):
    """Every button assignment on the triangular reachable part of the board."""
    pixels = [r*n+c for r in range(n) for c in range(r+1)]
    cases = 1 << len(pixels)
    limit = 2*len(pixels)-n
    latest = total = 0
    for code in range(cases):
        truth = {p: code >> i & 1 for i, p in enumerate(pixels)}
        fabric = Fabric(n, "linked")
        won = False
        for episode in range(1, limit+3):
            col = 0
            reward = None
            for r in range(n):
                p = n*r+col
                taps = fabric.clock(1 << p, pins(reward, False))
                right = (taps & 1) == truth[p]
                if col == r and right:
                    assert not fabric.closed.left >> p & 1
                reward = (int(col == n-1) - 0.01/n) if right else 0.
                col = col+1 if right else max(0, col-1)
            fabric.clock(0, pins(reward, True))
            # No exit on the winning route may have been eliminated.
            for p in range(0, n*n, n+1):
                assert not fabric.closed.left >> p & 1
                assert not (fabric.button.left >> p & 1) or truth[p] == 1
            if won:
                assert reward > 0
                break
            if reward > 0:
                won = True
                misses = [i for i in range(n) if truth[i*(n+1)]]
                assert episode == 1+len(misses)+2*len(descendants(n, misses))
                total += episode
                latest = max(episode, latest)
        else:
            raise AssertionError((n, code))
    return dict(size=n, assignments=cases, sum_first_win=total, latest_first_win=latest)


if __name__ == "__main__":
    print(json.dumps(dict(or_cases=or_table(), literal_frames=networks(),
                          exhaustive=[small(n) for n in (2, 3, 4)]), indent=2))
