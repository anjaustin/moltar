"""Read-only scoring and selection of the one-message intervention."""
from hashlib import sha256
from struct import Struct

# Lit input pixel, reward from preceding transition, five pulse taps.
RECORD = Struct("<HdB")
END = 65535
EPISODES = 10_000


def summarize(trace, size, mode):
    assert len(trace) == RECORD.size * (size+1) * EPISODES
    first = None
    wins = tail = last_loss = moves = messages = received = 0
    changes = closures = lost = 0
    prev = END
    episode = 1
    for pixel, reward, taps in RECORD.iter_unpack(trace):
        if prev != END:
            moves += int(reward != 0)
            if taps & 8:
                changes += 1
                # A nonzero reward means a right action. Only the scorer
                # checks if this action lay on the unique winning route.
                row, col = divmod(prev, size)
                lost += int(row == col and reward != 0)
            closures += int(bool(taps & 16))
        if pixel == END:
            if reward > 0:
                first = first or episode
                wins += 1
                tail += int(episode > EPISODES-1000)
            else:
                last_loss = episode
            episode += 1
        elif mode in ("linked", "swapped") and taps & 4:
            messages += 1
            received += int(bool(taps & 8))
        prev = pixel
    assert episode == EPISODES+1 and prev == END
    return dict(size=size, wins=wins, failures=EPISODES-wins, first_win=first,
                last_loss=last_loss, final_thousand=tail, paid_moves=moves,
                return_units=wins*100*size-moves, messages=messages,
                message_changes=received, changes=changes, closures=closures,
                changes_after_correct=lost, trace_sha256=sha256(trace).hexdigest())


def select(trace, size, first):
    """Earliest real 0→1 report on the route of the first success. Byte offset."""
    if first is None:
        return None
    stride = RECORD.size * (size+1)
    start = (first-1)*stride
    route = {x for x, _, _ in RECORD.iter_unpack(trace[start:start+stride]) if x != END}
    previous = END
    for i, (pixel, _, taps) in enumerate(RECORD.iter_unpack(trace[:start])):
        if previous in route and pixel != END and taps & 30 == 14:
            return i * RECORD.size
        previous = pixel
    return None


def compare(original, blocked, size, offset):
    """Compare the real replay through the recipient's next choice."""
    width = RECORD.size
    stride = width * (size+1)
    assert original[:offset] == blocked[:offset]
    sender, _, pulses = RECORD.unpack_from(original, offset)
    receiver, _, old = RECORD.unpack_from(original, offset-width)
    cut_pulses = RECORD.unpack_from(blocked, offset)[2]
    assert pulses ^ cut_pulses == 12 and old & 1 == 0
    assert original[offset:offset+width-1] == blocked[offset:offset+width-1]

    def revisit(trace):
        for pos in range(offset+width, len(blocked), width):
            pixel, _, taps = RECORD.unpack_from(trace, pos)
            if pixel == receiver:
                return pos, taps & 1
        return None, None

    def outcomes(trace):
        return [k//stride for k in range(stride, len(blocked)+1, stride)
                if RECORD.unpack_from(trace, k-width)[1] > 0]

    pos, a = revisit(original)
    other, b = revisit(blocked)
    same = (pos is not None and pos == other and
            original[offset+width:pos+width-1] == blocked[offset+width:pos+width-1])
    wins, missed = outcomes(original), outcomes(blocked)
    return dict(size=size, report_episode=offset//stride+1,
                sender=list(divmod(sender, size)), receiver=list(divmod(receiver, size)),
                same_inputs=same, next_episode=pos//stride+1 if pos is not None else None,
                linked_button=a, blocked_button=b, linked_first=wins[0],
                blocked_first=missed[0] if missed else None,
                linked_wins=len(wins), blocked_wins=len(missed), horizon=len(blocked)//stride,
                prefix_sha256=sha256(original[:offset]).hexdigest(),
                blocked_sha256=sha256(blocked).hexdigest())


def totals(rows):
    keys = ("wins", "failures", "final_thousand", "paid_moves", "messages",
            "message_changes", "changes", "closures", "changes_after_correct", "passed")
    result = {key: sum(row[key] for row in rows) for key in keys}
    result["steps"] = sum(row["size"]*EPISODES for row in rows)
    result["logical_ticks"] = sum(row["hardware"]["ticks"]*(row["size"]+1)*EPISODES
                                  for row in rows)
    return result
