"""Exact, two-queue observation experiments. No model, traffic prior or sampling."""
from functools import lru_cache
from itertools import product


def size(mask):
    return bin(mask).count("1")


def bits(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def subsets(mask):
    current = mask
    while True:
        yield current
        if not current:
            return
        current = (current - 1) & mask


def bands(yards, boundary):
    low = sum(1 << i for i, y in enumerate(yards) if y < boundary)
    high = ((1 << len(yards)) - 1) ^ low
    assert low and high
    return low, high


def local(group, seen, counted, goal):
    """A settled local test returns its value and only the rows it needs."""
    assert goal in ("both", "either")
    want = goal == "both"  # Any counted play? Otherwise: all counted?
    witness = group & seen & (counted if want else ~counted)
    if witness:
        return want, witness & -witness
    if not group & ~seen:
        return not want, group
    return None


def proof(groups, seen, counted, goal):
    assert not counted & ~seen
    combined = 0
    for group in groups:
        answer = local(group, seen, counted, goal)
        if answer is not None:
            value, citations = answer
            if value == (goal == "either"):
                return value, citations
            combined |= citations
    if all(combined & group for group in groups):
        return goal == "both", combined
    return None


def observer(groups, rule):
    """Yield an action (one play); receive one bit. No access to the world or goal."""
    queues = list(groups)
    current = 0
    while any(queues):
        if not queues[current]:
            current ^= 1
        action = queues[current] & -queues[current]
        queues[current] ^= action
        signal = yield action
        assert signal in (0, 1)
        current ^= int(rule[signal])


def schedule(groups, rule, world, goal, sensor):
    """Only the environment can read world. Return masks after 0, 1, … reads."""
    assert sensor in ("local", "raw")
    seen = counted = 0
    trace = [0]
    agent = observer(groups, rule)
    action = next(agent)
    while True:
        assert not seen & action and size(action) == 1
        seen |= action
        reply = action & world
        counted |= reply
        group = groups[0] if groups[0] & action else groups[1]
        signal = bool(reply) if sensor == "raw" else local(group, seen, counted, goal) is not None
        trace.append(seen)
        try:
            action = agent.send(int(signal))
        except StopIteration:
            assert seen == groups[0] | groups[1]
            return tuple(trace)


def truth(groups, world, goal):
    """Separate, complete-world definition with no reference to selected rows."""
    if goal == "both":
        return all(any(world & i for i in bits(group)) for group in groups)
    return any(all(world & i for i in bits(group)) for group in groups)


def certificates(groups, goal):
    """Check every partial answer and every proof against all its completions.

    ready[seen] is a bit set of the complete worlds decided by those reads.
    """
    full = groups[0] | groups[1]
    assert all(groups) and not groups[0] & groups[1] and not full & (full + 1)
    labels = [truth(groups, w, goal) for w in range(full + 1)]

    @lru_cache(None)
    def possible(seen, counted):
        return {labels[counted | other] for other in subsets(full ^ seen)}

    ready = [0] * (full + 1)
    for seen in range(full + 1):
        for counted in subsets(seen):
            answer = proof(groups, seen, counted, goal)
            targets = possible(seen, counted)
            assert (answer is not None) == (len(targets) == 1)
            if answer is None:
                continue
            value, ids = answer
            assert targets == {value} and ids and not ids & ~seen
            assert possible(ids, counted & ids) == targets
            for other in subsets(full ^ seen):
                ready[seen] |= 1 << (counted | other)
    assert possible.cache_info().currsize == 3**size(full)
    possible.cache_clear()
    return ready


def calibrate():
    """Compare all four switches on a separate six-item inventory."""
    groups = (0b000111, 0b111000)
    ready = certificates(groups, "both")
    result = {}
    for sensor in ("local", "raw"):
        scores = {}
        for pair in product("01", repeat=2):
            rule = "".join(pair)
            masks = [schedule(groups, rule, w, "both", sensor)[3] for w in range(64)]
            scores[rule] = sum(bool(ready[m] & (1 << w)) for w, m in enumerate(masks))
        result[sensor] = dict(scores=scores, rule=max(scores, key=scores.get))
    return result


def optimum(ready):
    """Best proof count at each budget, and least total reads with early stopping."""
    full = len(ready) - 1

    @lru_cache(None)
    def adaptive(seen, counted):
        remaining = full ^ seen
        n = size(remaining)
        if ready[seen] & (1 << counted):
            # 'counted' represents one completion; readiness is constant on this cell.
            return (1 << n,) * (n + 1), 0
        branches = []
        for i in bits(remaining):
            a, ca = adaptive(seen | i, counted)
            b, cb = adaptive(seen | i, counted | i)
            branches.append((tuple(x + y for x, y in zip(a, b)), ca + cb))
        curve = (0,) + tuple(map(max, zip(*(v for v, _ in branches))))
        return curve, (1 << n) + min(c for _, c in branches)

    @lru_cache(None)
    def fixed(seen):
        if seen == full:
            return 0
        # Even with a fixed order, a reader can stop when a proof appears.
        cost = len(ready) - size(ready[seen])
        return cost + min(fixed(seen | i) for i in bits(full ^ seen))

    curve, cost = adaptive(0, 0)
    static_cost = fixed(0)
    adaptive.cache_clear()
    fixed.cache_clear()
    return list(curve), cost, static_cost


def nondominated(vectors):
    """Discard a continuation only if another is at least as good in every state."""
    return {v for v in vectors if not any(
        v != w and all(a <= b for a, b in zip(v, w)) for w in vectors)}


def channel_limit(lengths, budget, slots, sensor):
    """Maximize proofs with a one-bit message at each specified read.

    Each candidate routing tree has four scores for the two witness flags.
    For 'both', the witness is a counted play; for 'either', a void one.
    Complementing every outcome exchanges the goals. No raw outcomes are
    available to the receiver except through the selected messages.
    """
    assert sensor in ("local", "raw", "any")
    assert all(0 < t < budget for t in slots)
    n = sum(lengths)

    @lru_cache(None)
    def trees(remaining):
        t = n - sum(remaining)
        if t == budget:
            # Both witnesses, or one band exhausted with none, settle the goal.
            return {tuple((1 << (n - t)) if (flags == 3 or any(
                not left and not flags & (1 << j) for j, left in enumerate(remaining)
            )) else 0 for flags in range(4))}
        choices = set()
        for j, left in enumerate(remaining):
            if not left:
                continue
            flag = 1 << j
            child = list(remaining)
            child[j] -= 1
            options = trees(tuple(child))
            # The next action may depend only on the message, if any.
            pairs = product(options, repeat=2) if t+1 in slots else ((v, v) for v in options)
            for zero, one in pairs:
                scores = []
                for f in range(4):
                    if sensor == "any":
                        # The encoder knows the observed prefix but no future reply.
                        miss = max(zero[f], one[f])
                        hit = max(zero[f | flag], one[f | flag])
                    else:
                        settled = sensor == "local" and (left == 1 or f & flag)
                        miss = (one if settled else zero)[f]
                        hit = one[f | flag]
                    scores.append(miss + hit)
                choices.add(tuple(scores))
        return nondominated(choices)

    answer = max(v[0] for v in trees(tuple(lengths)))
    trees.cache_clear()
    return answer
