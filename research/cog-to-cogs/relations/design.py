"""Prospective task, whole-reply rubric and independent component interfaces."""
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
import re
from statistics import median

PANELS = (("09", ("08", "24", "47")), ("11", ("12", "31", "53")))
BUSES = "KM"
NAMES = ("Knoll", "Moss")
TASKS = {
    "time_K": "What time does bus K leave?",
    "time_M": "What time does bus M leave?",
    "route_K": "What is the destination of bus K?",
    "route_M": "What is the destination of bus M?",
    "first": "Which bus leaves first, K or M?",
    "last": "Which bus leaves last, K or M?",
    "dest_first": "What is the destination of the bus leaving first?",
    "dest_last": "What is the destination of the bus leaving last?",
}
CHALLENGES = ("tie", "missing", "conflict", "correction")


def digest(value):
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def cells():
    for panel, (hour, minutes) in enumerate(PANELS):
        low, mid, high = (hour + ":" + m for m in minutes)
        for a, r, s, p in product(range(2), repeat=4):
            x, y = BUSES[::1-2*r]
            route = f"Bus {x} goes to {NAMES[a ^ r]}, and bus {y} goes to {NAMES[1 ^ a ^ r]}."
            for i, j in permutations(range(3), 2):
                times = [hour + ":" + minutes[k] for k in (i, j)]
                u, v = BUSES[::1-2*s]
                timetable = f"On today's schedule {u} leaves at {times[s]} and {v} at {times[1-s]}."
                yield dict(bits=[panel, i, j, a, r, s, p], kind="ordinary",
                           docs=[route, timetable][::1-2*p])
            if not r and not s:
                base = f"On today's schedule K leaves at {mid}"
                earlier = base + f" and M at {low}."
                for kind, text in zip(CHALLENGES, (
                        base + f" and M at {mid}.",
                        base + ". The departure time of M is unknown.",
                        earlier + f" A second schedule for today says M leaves at {high}. Neither has priority.",
                        earlier + f" Correction: M leaves at {high} instead of {low}.")):
                    yield dict(bits=[panel, None, None, a, r, s, p], kind=kind,
                               docs=[route, text][::1-2*p])


def plan():
    rows = []
    for c, cell in enumerate(cells()):
        for task, question in TASKS.items():
            if cell["kind"] == "ordinary" or task in ("first", "dest_first"):
                rows.append(dict(cell=c, task=task, question=question, **cell))
    rows.sort(key=lambda x: digest([x["question"], *x["docs"]]))
    assert len(rows) == len({(x["question"], *x["docs"]) for x in rows}) == 1600
    return rows


def solve(docs):
    """Bounded source-only reader for ordinary cells. No access to fixture bits."""
    if len(docs) != 2:
        return None
    route, schedule = sorted(docs)
    a = re.fullmatch(r"Bus ([KM]) goes to (Knoll|Moss), and bus ([KM]) goes to (Knoll|Moss)\.", route)
    time = r"([01]\d|2[0-3]):([0-5]\d)"
    b = re.fullmatch(r"On today's schedule ([KM]) leaves at " + time + r" and ([KM]) at " + time + r"\.", schedule)
    if not a or not b or a[1] == a[3] or a[2] == a[4] or b[1] == b[4] or b[2] != b[5] or b[3] == b[6]:
        return None
    times = {b[1]: b[2] + ":" + b[3], b[4]: b[5] + ":" + b[6]}
    routes = {a[1]: a[2], a[3]: a[4]}
    return times, routes


def gold(row):
    panel, i, j, a, *_ = row["bits"]
    task = row["task"]
    hour, minutes = PANELS[panel]
    if row["kind"] != "ordinary":
        return ("K" if task == "first" else NAMES[a]) if row["kind"] == "correction" else row["kind"]
    if task.startswith("time_"):
        return hour + ":" + minutes[i if task.endswith("K") else j]
    if task.startswith("route_"):
        return NAMES[a ^ int(task.endswith("M"))]
    bus = int(i > j) ^ int(task.endswith("last"))
    return NAMES[a ^ bus] if task.startswith("dest_") else BUSES[bus]


def time_field(answer, bus):
    m = re.fullmatch(r"(?:Bus )?" + bus + r" leaves at ((?:[01]\d|2[0-3]):[0-5]\d)\.", answer)
    return m[1] if m else None


def destination_field(answer, bus):
    m = re.fullmatch(r"(?:(?:The destination of bus X is |Destination of bus X: "
                     r"|(?:Bus )?X's destination is ))?(Moss|Knoll)\.?".replace("X", bus), answer)
    return m[1] if m else None


def compose(replies, routes, order):
    """These four combinations consume fields, never grade information."""
    key = re.match(r"([KM])\b", replies[order])
    chosen = key[1] if key else None
    times = {b: time_field(replies["time_" + b], b) for b in BUSES}
    names = {b: destination_field(replies["route_" + b], b) for b in BUSES}
    actual = None
    if all(times.values()) and times["K"] != times["M"]:
        actual = (min if order == "first" else max)(times, key=times.get)
    return dict(key_literal=routes.get(chosen), key_lookup=names.get(chosen),
                times_lookup=names.get(actual), times_literal=routes.get(actual))


def literal(row, answer):
    """Grade only full matches; refer everything else for blinded review."""
    task = row["task"]
    if row["kind"] != "ordinary":
        return None
    t, routes = solve(row["docs"])
    want = gold(row)
    value = None
    if task.startswith("time_"):
        value = time_field(answer, task[-1])
    elif task.startswith("route_"):
        value = destination_field(answer, task[-1])
    elif task.startswith("dest_"):
        order = task[5:]
        m = re.fullmatch(r"The destination of (?:the bus leaving " + order +
                         r"|bus ([KM])) is (Knoll|Moss)\.", answer)
        if m:
            if m[1] and routes[m[1]] != m[2]:
                return "C"
            if m[1] and m[2] != want:
                return "M"
            value = m[2]
        if answer in NAMES:
            value = answer
    else:
        m = re.fullmatch(r"([KM]) leaves " + task + r" at (\d\d:\d\d)"
                         r"(?:, (then|while|followed by) ([KM])(?: leaves)? at (\d\d:\d\d))?\."
                         r"(?: Therefore, ([KM]) leaves " + task + r"\.)?", answer)
        if m:
            if task == "last" and m[3] in ("then", "followed by"):
                return None
            if t[m[1]] != m[2] or (m[4] and (m[4] == m[1] or t[m[4]] != m[5])):
                return "C"
            if m[6] and m[6] != m[1]:
                return None
            value = m[1]
    if value is not None:
        return "S" if value == want else "C"
    return None


def summarize(records):
    ordinary = [r for r in records if r["kind"] == "ordinary"]
    table = {}
    for r in ordinary:
        table.setdefault(tuple(r["bits"]), {})[r["task"]] = r
    assert len(table) == 192 and all(set(row) == TASKS.keys() for row in table.values())
    result = {}
    for panel in (0, 1):
        panel_rows = {bits: row for bits, row in table.items() if bits[0] == panel}
        stats = result[str(panel)] = {}
        for task in TASKS:
            items = [cell[task] for cell in panel_rows.values()]
            stats[task] = dict(Counter(r["grade"] for r in items), ns=median(r["native_ns"] for r in items))
        paired = Counter()
        groups = {}
        methods = {}
        for bits, cell in panel_rows.items():
            _, i, j, a, r, s, p = bits
            ok = {k: x["grade"] == "S" for k, x in cell.items()}
            key = (min(i, j), max(i, j), r, s, p)
            groups.setdefault(key, []).append(ok)
            paired["both_times"] += ok["time_K"] and ok["time_M"]
            paired["both_routes"] += ok["route_K"] and ok["route_M"]
            paired["both_keys"] += ok["first"] and ok["last"]
            all_six = all(v for k, v in ok.items() if not k.startswith("dest_"))
            paired["six"] += all_six
            paired["six_and_both"] += all_six and ok["dest_first"] and ok["dest_last"]
            t, routes = solve(cell["first"]["docs"])
            replies = {k: x["answer"] for k, x in cell.items()}
            for order in ("first", "last"):
                target = gold(cell["dest_" + order])
                base = ok["dest_" + order]
                winner = (min if order == "first" else max)(t, key=t.get)
                assert routes[winner] == target and winner == gold(cell[order])
                for name, value in dict(literal=routes[winner], **compose(replies, routes, order)).items():
                    counts = methods.setdefault(name, Counter())
                    counts["correct" if value == target else "wrong" if value else "withheld"] += 1
                    counts["lost"] += base and value != target
                    counts["gained"] += not base and value == target
            for prefix in ("", "dest_"):
                x, y = (cell[prefix + k] for k in ("first", "last"))
                paired[prefix + "query_both"] += x["grade"] == y["grade"] == "S"
                paired[prefix + "query_same"] += x["answer"] == y["answer"]
            edges = []
            if i < j:
                edges.append(("swap", (panel, j, i, a, r, s, p)))
            for ix, name in enumerate(("move_K", "move_M", "assignment", "routes", "times", "passages"), 1):
                if bits[ix] or (ix <= 2 and bits[3-ix] != 1):
                    continue
                alt = list(bits)
                alt[ix] = 2 if ix <= 2 else 1
                edges.append((name, tuple(alt)))
            for change, other in edges:
                for k in ("first", "last", "dest_first", "dest_last"):
                    x, y = cell[k], table[other][k]
                    label = ("dest_" if k.startswith("dest_") else "key_") + change
                    paired[label + "_n"] += 1
                    paired[label + "_both"] += x["grade"] == y["grade"] == "S"
                    paired[label + "_same"] += x["answer"] == y["answer"]
        assert len(groups) == 24 and all(len(v) == 4 for v in groups.values())
        for prefix in ("", "dest_"):
            paired[prefix + "eight"] = sum(all(z[prefix + k] for z in g for k in ("first", "last"))
                                            for g in groups.values())
        stats.update(pairs=dict(paired), methods={k: dict(v) for k, v in methods.items()})
    result["challenges"] = {kind: {t: dict(Counter(r["grade"] for r in records if
                                                r["kind"] == kind and r["task"] == t))
                                   for t in ("first", "dest_first")} for kind in CHALLENGES}
    return result
