"""Post-study analysis. Reads the raw recording, no imports from the experiment."""
from collections import Counter, defaultdict
from hashlib import sha256
import json


def listen(order, variant, output):
    colors = "red blue green white gold pink amber violet silver orange".split()
    rooms = "hall kitchen lounge study bedroom office nursery pantry attic basement".split()
    words = output.decode().split()
    if " ".join(words).encode() != output:
        return None
    if order == "adjacent":
        template = "set the C R lamp to P"
    elif order == "reordered":
        template = "in my R set the C lamp to P"
    elif order == "shared":
        template = "set the C lamp in the R to P"
    else:
        template = "set the C lamp in my R to P"
    slots = template.split()
    if len(slots) != len(words) or any(t != w and len(t) > 1 for t, w in zip(slots, words)):
        return None
    try:
        color = colors.index(words[slots.index("C")])
        room = rooms.index(words[slots.index("R")])
        power = ["off", "on"].index(words[-1])
    except ValueError:
        return None
    if variant in {"surprise", "remap"}:
        color, room, power = (color+3) % 10, (room+3) % 10, 1-power
    return 10*color+room, power


def edges(words):
    return zip([None]+words, words+[None])


def recount(path, original):
    ledger = original["ledger"]
    assert sha256(path.read_bytes()).hexdigest() == ledger["sha256"]
    counts, effects, language, surface, spans = Counter(), defaultdict(Counter), {}, {}, {}
    pending = None
    for row in map(json.loads, path.read_bytes().splitlines()):
        tag, name = row[:2]
        counts[tag] += 1
        assert tag == "effect" or pending is None
        if tag == "fit":
            mode = row[2]
            records = [bytes.fromhex(text).split() for text, _ in row[-1]]
            seen = {w for words in records for w in words}
            allowed = {p for words in records for p in edges(words)}
        elif tag == "free" and name[0] == "room":
            _, order, variant = name
            split, target = row[2]
            key = "/".join((order, variant, mode, row[3], split))
            needed, output = map(bytes.fromhex, row[7:9])
            legal = listen(order, variant, output) if row[9] == "end" else None
            pending = key, target, legal
            if (variant, mode, row[3], split) == ("primary", "learn", "transfer", "new"):
                misses = [e for e in edges(needed.split()) if e not in allowed]
                dist = surface.setdefault(order, Counter())
                dist.update(records=1, reachable=int(not misses), absent_transitions=len(misses))
        elif tag == "effect":
            key, target, command = pending
            assert name == key and row[2] == target
            pending = None
            initial, final, bit, ok = row[3:]
            i, j, b = target
            lamps = [1-b]*100
            assert initial == sum(x << l for l, x in enumerate(lamps))
            if command:
                lamps[command[0]] = command[1]
            assert final == sum(x << l for l, x in enumerate(lamps)) and bit == 2**(10*i+j)
            wrong = any(x == b for l, x in enumerate(lamps) if l != 10*i+j)
            assert ok == (lamps[10*i+j] == b and not wrong)
            effects[key].update(cases=1, legal=int(command is not None), objective=int(ok),
                                collateral=int(wrong), untouched=int(initial == final))
        elif tag == "forced" and mode == "learn":
            _, (_, fold), (file, paragraph), arm, raw, steps = row
            text = bytes.fromhex(raw).split()
            assert len(steps) == len(text)+1
            eligible = []
            for (a, b), (target, guess, source) in zip(edges(text), steps):
                why = ("unseen_target" if b is not None and b not in seen else
                       "unseen_predecessor" if a is not None and a not in seen else
                       "absent_transition" if (a, b) not in allowed else "reachable")
                assert (target < 0) == (b is not None and b not in seen)
                hit = guess == target and target >= 0
                assert not hit or why == "reachable"
                eligible.append((why, hit, source))
            language.setdefault((fold, file, paragraph), {})[arm] = eligible
            free = [(a, b) in allowed for a, b in list(edges(text))[8:]]
            spans.setdefault("within" if fold == "within" else "files", Counter()).update(
                cases=1, whole_suffix_reachable=int(all(free)), first_reachable=int(free[0]))
    assert pending is None and counts == ledger["events"]
    assert set(effects) == set(original["room"]["scores"])
    for key, result in effects.items():
        assert all(original["room"]["scores"][key][k] == n for k, n in result.items())
    by_split = defaultdict(Counter)
    for (fold, file, paragraph), arms in language.items():
        assert len(arms) == 3 and len({len(v) for v in arms.values()}) == 1
        result = by_split["within" if fold == "within" else "files"]
        for a, b, c in zip(arms["last"], arms["direct"], arms["transfer"]):
            assert a[0] == b[0] == c[0]
            result[c[0]] += 1
            result[c[2]+"_hits"] += c[1]
            result.update(steps=1, hits=int(c[1]), last_hits=int(a[1]), direct_arm_hits=int(b[1]),
                          gained=int(c[1] and not a[1]), lost=int(a[1] and not c[1]),
                          transfer_gained=int(c[1] and not b[1]), transfer_lost=int(b[1] and not c[1]))
    # Suffix availability was recorded once for each of the three decoders.
    for row in spans.values():
        for k in row:
            assert row[k] % 3 == 0
            row[k] //= 3
    return dict(events=counts, effects_checked=len(effects), room=surface, english=by_split,
                continuations=spans)
