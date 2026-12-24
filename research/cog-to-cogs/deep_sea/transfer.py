"""Post-run audit: when was each conclusion available, and who used it?"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from recount import FRAME, generate
from bsuite_audit import checked_results, read_trace


def descendants(n, misses):
    """Losing squares reachable from the diagonal errors, ignoring button labels."""
    dead = {(i+1, max(0, i-1)) for i in misses if i+1 < n}
    for r in range(n-1):
        for c in range(r):
            if (r, c) in dead:
                dead.update(((r+1, max(0, c-1)), (r+1, c+1)))
    return {r*n+c for r, c in dead}


def inspect(trace, row, pair, misses):
    """Read the recorded taps. A change belongs to the preceding choice."""
    n = row["size"]
    assert sha256(trace).hexdigest() == row["trace_sha256"]
    assert len(trace) == 10000*(n+1)*FRAME.size
    first, evidence, users = {}, defaultdict(list), defaultdict(set)
    counts = Counter()
    changes = 0
    for i, (p, reward, taps) in enumerate(FRAME.iter_unpack(trace)):
        episode, step = divmod(i, n+1)
        episode += 1
        end = step == n
        assert (p == 65535 if end else p//n == step)
        if not end:
            first.setdefault(p, episode)
            assert bool(taps & 2) == bool(taps & 4) == (len(evidence[p]) == 2)
        if taps & 8:
            assert step and taps & 4 and len(evidence[previous]) == action
            assert bool(taps & 16) == bool(action)
            evidence[previous].append((episode, action, p))
            changes += 1
            if not end:
                assert previous not in users[p]
                users[p].add(previous)
                closed = evidence[p][-1][0]
                assert closed < episode
                counts["report_updates"] += 1
                if closed < first[previous]:
                    assert len(users[p]) == 2
                    counts["sender_closed_before_recipient_ever_acted"] += 1
                if previous % (n+1) == 0:
                    # A correction on the winning route must lead right on
                    # the very next visit, one episode later.
                    assert action == 0 and reward == 0
                    again = (i+n)*FRAME.size
                    target, _, choice = FRAME.unpack_from(trace, again)
                    successor, paid, _ = FRAME.unpack_from(trace, again+FRAME.size)
                    assert target == previous and choice & 1
                    assert successor == target+n+1 and paid < 0
                    counts["route_report_updates"] += 1
                    if episode == first[previous]:
                        assert closed < first[previous] and len(users[p]) == 2
                        counts["route_first_visit_reuse"] += 1
                    else:
                        assert episode == pair["report_episode"]
                        assert list(divmod(previous, n)) == pair["receiver"]
                        assert list(divmod(p, n)) == pair["sender"]
                        counts["route_selected_interventions"] += 1
            else:
                assert reward <= 0
                counts["terminal_updates"] += 1
        if end:
            assert changes == int(reward <= 0)
            changes = 0
        previous, action = p, taps & 1
    dead = descendants(n, misses)
    assert dead == {p for p in evidence if len(evidence[p]) == 2} == set(users)
    assert {i for i in range(n) if evidence[i*(n+1)]} == set(misses)
    assert row["failures"] == len(misses)+2*len(dead) == row["first_win"]-1
    assert row["closures"] == len(dead) and row["message_changes"] == counts["report_updates"]
    assert counts["route_selected_interventions"] == 1
    counts["route_corrections"] = len(misses)
    counts["sources_with_two_recipients"] = sum(len(v) == 2 for v in users.values())
    counts["sources_with_one_recipient"] = sum(len(v) == 1 for v in users.values())
    assert all(len(v) in (1, 2) for v in users.values())
    if n == 10:
        assert evidence[20] == [(57, 0, 30), (72, 1, 31)]
        assert evidence[11] == [(73, 0, 20)]
        assert evidence[97] == [(61, 0, 65535), (62, 1, 65535)]
        assert users[97] == {86, 88} and evidence[86][-1] == (63, 1, 97)
        assert first[88] == 76 and evidence[88] == [(76, 0, 97)]
    return counts


def audit(raw=None):
    data = checked_results(HERE, raw)
    buttons = bytes(map(int, "".join((HERE / "mapping.txt").read_text().split())))
    totals = Counter()
    for row, cost, pair in zip(data["arms"]["linked"]["rows"], data["arms"]["cost"]["rows"],
                               data["single_message"]):
        n = row["size"]
        assert n == cost["size"] == pair["size"]
        misses = [i for i in range(n) if buttons[i*(n+1)]]
        assert cost["failures"] == len(misses) == cost["first_win"]-1
        if raw:
            trace = read_trace(raw / "linked" / f"{n}.zlib", 10000*(n+1)*FRAME.size,
                               row["trace_sha256"])
        else:
            trace = generate(n, "linked", buttons)[0]
        totals.update(inspect(trace, row, pair, misses))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?")
    print(json.dumps(audit(parser.parse_args().raw), indent=2, sort_keys=True))
