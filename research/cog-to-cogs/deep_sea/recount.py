"""Independent replay using a three-valued record and integer grid coordinates.

No circuit, simulator, live runner or public scoring imports. Optional argument
compares every reconstructed byte and upstream CSV row with local evidence.
"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
from struct import Struct
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from bsuite_audit import checked_results, read_trace

FRAME = Struct("<HdB")
SIZES = tuple(range(10, 51, 2))
LOGGED = (*range(1, 10),
          *(m*v for m in (1, 10, 100) for v in (10, 12, 14, 17, 20, 25, 30, 40, 50, 60, 70, 80, 90)),
          10000)


def generate(n, mode, buttons, episodes=10000, block=-1):
    """Every pixel stores 0=first option, 1=second option or 2=closed."""
    state = bytearray(n*n)
    cost = 0.01/n
    trace = bytearray()
    rewards = []
    events = []
    choice = None
    linked = mode in ("linked", "swapped")
    for episode in range(episodes):
        column, previous, reward = 0, None, 0.
        paid = sent = useful = flips = retired = lost = 0
        for row in range(n+1):
            end = row == n
            idx = 65535 if end else row*n + column
            report = not end and state[idx ^ int(mode == "swapped")] == 2
            action = int(not end and state[idx] == 1)
            # Decide whether to update the previous square. Each row occurs
            # just once in an episode, so the old option is still available.
            if mode == "alternating":
                signal = bool(row and reward <= 0)
            elif mode == "cost":
                signal = bool(row and reward == 0)
            elif end:
                signal = reward <= 0
            else:
                signal = linked and report and len(trace) != block
            sent += int(linked and not end and signal)
            change = bool(signal and row and state[previous] < 2)
            if change:
                flips += 1
                diagonal = previous == (row-1)*(n+1)
                lost += int(diagonal and reward != 0)
                if linked and not end:
                    useful += 1
                    if diagonal and state[previous] == 0 and choice is None:
                        choice = len(trace)
                state[previous] += 1
                if mode == "alternating":
                    state[previous] %= 2
            closed = change and state[previous] == 2
            retired += int(closed)
            code = action + 2*report + 4*signal + 8*change + 16*closed
            trace.extend(FRAME.pack(idx, reward, code))
            if not end:
                previous = idx
                if buttons[idx] == action:
                    reward = (1. if column == n-1 else 0.) - cost
                    column += 1
                    paid += 1
                else:
                    reward = 0.
                    column = max(0, column-1)
        rewards.append(int(reward > 0))
        events.append((paid, sent, useful, flips, retired, lost))
        # A stationary episode repeats deterministically, including all
        # taps. A scheduled intervention could break this shortcut.
        if not flips and block < episode*FRAME.size*(n+1):
            copies = episodes-episode-1
            trace.extend(trace[-FRAME.size*(n+1):]*copies)
            rewards.extend([rewards[-1]]*copies)
            events.extend([events[-1]]*copies)
            break
    return trace, rewards, choice, tuple(map(sum, zip(*events)))


def inventory(n, mode):
    m = n*n
    levels = m.bit_length()
    k = 2**levels
    # Two copies per populated leaf, four for each higher node.
    leaves = m + 1 + (m if mode in ("linked", "swapped") else 0)
    copies = 2*leaves + 4*(k-2) + m*(6 if mode == "alternating" else 7)
    return dict(specialists=m, sites=6*m+3+8*(k-1), ticks=12+3*levels,
                copies=copies, or_cells=2*(k-1), output_tick=1+3*levels, max_delay=3)


def csv_check(directory, index, trace, n):
    with (directory / "csv" / f"bsuite_id_-_deep_sea-{index}.csv").open() as f:
        logged = list(csv.DictReader(f))
    assert [int(x["episode"]) for x in logged] == list(LOGGED)
    total = value = 0.
    finished = wins = k = 0
    for pixel, reward, _ in FRAME.iter_unpack(trace):
        total += reward
        value += reward
        if pixel == 65535:
            finished += 1
            wins += int(reward > 0)
            if finished == LOGGED[k]:
                row = {name: float(v) for name, v in logged[k].items()}
                assert row == dict(episode=finished, episode_len=n, steps=finished*n,
                                   total_return=total, episode_return=value,
                                   denoised_return=wins, total_bad_episodes=finished-wins), row
                k += 1
            value = 0.
    assert finished == 10000 and k == len(logged)


def paired(n, buttons, original, rewards, at, raw):
    if at is None or not any(rewards):
        return dict(size=n, absent=True)
    first = rewards.index(1)+1
    end = first+1
    other, outcomes, _, _ = generate(n, "linked", buttons, end, at)
    digest = sha256(other).hexdigest()
    if raw:
        assert read_trace(raw / "linked" / f"{n}-block.zlib", len(other), digest) == other
    step = FRAME.size
    stride = (n+1)*step
    sender = FRAME.unpack_from(original, at)[0]
    receiver = FRAME.unpack_from(original, at-step)[0]
    assert original[:at+step-1] == other[:at+step-1]
    assert original[at+step-1] ^ other[at+step-1] == 12
    # The recipient on the winning prefix will next be encountered in
    # the very next episode. Check this from both independent histories.
    revisit = at-step+stride
    assert all(FRAME.unpack_from(t, revisit)[0] == receiver for t in (original, other))
    assert original[at+step:revisit+step-1] == other[at+step:revisit+step-1]
    return dict(size=n, report_episode=at//stride+1, sender=list(divmod(sender, n)),
                receiver=list(divmod(receiver, n)), same_inputs=True,
                next_episode=revisit//stride+1, linked_button=original[revisit+step-1] & 1,
                blocked_button=other[revisit+step-1] & 1, linked_first=first,
                blocked_first=outcomes.index(1)+1 if any(outcomes) else None,
                linked_wins=sum(rewards[:end]), blocked_wins=sum(outcomes), horizon=end,
                prefix_sha256=sha256(original[:at]).hexdigest(),
                blocked_sha256=digest)


def verify(raw=None):
    data = checked_results(HERE, raw)
    bits = bytes(map(int, "".join((HERE / "mapping.txt").read_text().split())))
    assert len(bits) == 2500 and set(bits) == {0, 1}
    assert set(data["arms"]) == {"linked", "isolated", "swapped", "alternating", "cost"}
    assert len(data["single_message"]) == len(SIZES)
    for mode, arm in data["arms"].items():
        rows = []
        for index, size in enumerate(SIZES):
            trace, rewards, at, counts = generate(size, mode, bits)
            digest = sha256(trace).hexdigest()
            if raw:
                directory = raw / mode
                assert read_trace(directory / f"{size}.zlib", len(trace), digest) == trace
                csv_check(directory, index, trace, size)
            paid, sent, useful, flips, retired, lost = counts
            first = next((i for i in LOGGED if sum(rewards[:i])*10 > i), None)
            wins = sum(rewards)
            row = dict(size=size, wins=wins, failures=len(rewards)-wins,
                       first_win=rewards.index(1)+1 if wins else None,
                       last_loss=10000-rewards[::-1].index(0) if wins < 10000 else 0,
                       final_thousand=sum(rewards[-1000:]), paid_moves=paid,
                       return_units=100*size*wins-paid, messages=sent,
                       message_changes=useful, changes=flips, closures=retired,
                       changes_after_correct=lost, trace_sha256=digest,
                       hardware=inventory(size, mode), first_logged_solution=first,
                       passed=bool(first and first < 2**size + 100))
            assert row == arm["rows"][index], (mode, size, row)
            rows.append(row)
            if mode == "linked":
                assert paired(size, bits, trace, rewards, at, raw) == data["single_message"][index]
        assert rows == arm["rows"]
        totals = {k: sum(row[k] for row in rows) for k in
                  ("wins", "failures", "final_thousand", "paid_moves", "messages",
                   "message_changes", "changes", "closures", "changes_after_correct", "passed")}
        totals["steps"] = 10000*sum(SIZES)
        totals["logical_ticks"] = 10000*sum((r["size"]+1)*r["hardware"]["ticks"] for r in rows)
        totals["score"] = totals["passed"]/len(rows)
        assert totals == arm["totals"]
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path, nargs="?")
    results = verify(parser.parse_args().raw)
    for name, arm in results["arms"].items():
        print(name, arm["totals"])
    print("Intervention records verified:", len(results["single_message"]))
