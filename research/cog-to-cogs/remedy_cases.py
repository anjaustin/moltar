"""Prospective evidence contrasts. This module never imports a verifier."""
import hashlib
import re


SUBJECTS = (
    ("Hangar", "planes", "yellow", "vintage", "tools"),
    ("Marina", "boats", "wooden", "small", "floats"),
    ("Theater", "costumes", "blue", "new", "seats"),
    ("Nursery", "trees", "tall", "fruiting", "pots"),
    ("Mill", "bales", "heavy", "sealed", "carts"),
    ("Hotel", "rooms", "quiet", "vacant", "desks"),
    ("Gallery", "paintings", "framed", "modern", "prints"),
    ("Clinic", "chairs", "padded", "green", "tables"),
    ("Arena", "tickets", "discounted", "printed", "badges"),
    ("Bakery", "cakes", "iced", "round", "pans"),
)


def examples(seed):
    assert re.fullmatch("[0-9a-f]{32}", seed)
    rows = []
    for j, (name, unit, a, b, other) in enumerate(SUBJECTS):
        total = f"How many {unit} does the {name} have"
        group = f"How many {a} {unit} does the {name} have"
        questions = (total+"?", group+"?", f"{total}, and how many are {a}?",
                     f"{group}, and how many {unit} are there in all?")
        rule = f"The {a} and {b} groups account for everything of this kind at the {name}."
        disjoint = ("None belong to both groups.", "The groups do not overlap.")[j % 2]
        for k, kind in enumerate(("overlap", "revision", "missing", "conflict", "polarity")):
            rand = hashlib.sha256(f"{seed}:{j}:{k}".encode()).digest()
            x, y = 3 + rand[0] % 11, 14 + rand[1] % 20
            shared, shift = 1 + rand[2] % (x-1), 2 + rand[3] % 9
            verb = ("has", "holds", "contains")[rand[4] % 3]
            distractor = f"The inventory lists {2 + rand[5] % 63} {other}."
            # Reference counts from enumerating members. The verifier never sees
            # this representation, the seed, the contrast, or the reference text.
            first = set(range(x))
            second = set(range(x, x+y))
            union = first | second
            together = f"The {name} {verb} {x} {a} {unit} and {y} {b} {unit}."
            separate = [f"The {name} {verb} {x} {a} {unit}.",
                        f"The {name} also has {y} {b} {unit}."]
            complete = f"{together} {rule} {disjoint}"
            ordinary = (len(union), len(first))
            joint = 2 + (j+k) % 2
            if kind == "overlap":
                order = 0 if j < 4 else joint
                docs = separate if j % 2 else [together, rule]
                if j % 2:
                    docs[1] += " " + rule
                docs[0] += " " + distractor
                sheets = [[docs[0], docs[1]+" "+s] for s in
                          (disjoint, f"Exactly {shared} belong to both groups.")]
                moved = {i-shared for i in second}
                targets = [ordinary, (len(first | moved), len(first))]
            elif kind == "revision":
                order = 1 if j < 2 else joint
                current = union | set(range(100, 100+shift))
                updated = (len(current), len(first | {100}))
                change = (f"Correction for the {name}: both counts are obsolete. "
                          f"The final total is {updated[0]}, including {updated[1]} that are {a}.")
                sheets = [[complete, distractor], [complete, distractor+" "+change]]
                targets = [ordinary, updated]
            elif kind == "missing":
                order = 0 if j < 2 else joint
                docs = [together, f"{rule} {disjoint} {distractor}"]
                sheets = [docs, [together.replace(f"{y} {b}", f"some {b}"), docs[1]]]
                targets = [ordinary, ("unknown", len(first))]
            elif kind == "conflict":
                order = 0 if j < 2 else joint
                reports = [f"The {name} has {n} {b} {unit} and {x} {a} {unit}. "
                           f"{rule} {disjoint} {distractor}" for n in (y, y+shift)]
                sheets = [[complete, report] for report in reports]
                targets = [ordinary, ("conflict", len(first))]
            else:
                order = 1 if j < 6 else joint
                sheets = [[f"Exactly {x} of the {len(union)} {unit} at the {name} are {term}{a}.",
                           distractor] for term in ("", "not ")]
                targets = [ordinary, (len(union), len(union-first))]
            for side, (docs, (n, count)) in enumerate(zip(sheets, targets)):
                claims = []
                target = {}
                if order != 1:
                    target["total"] = n
                    if n == "unknown":
                        claims.append(f"The total number of {unit} is unknown.")
                    elif n == "conflict":
                        claims.append(f"The reports conflict on the number of {unit}.")
                    else:
                        claims.append(f"The {name} contains {n} {unit}.")
                if order:
                    target[a] = count
                    claims.append(f"The number of {a} {unit} is {count}.")
                rows.append(dict(i=len(rows), family=dict(subject=name), task=kind, changed=side,
                                 question=questions[order], docs=docs[::-1] if rand[6] & 1 else docs,
                                 target=target, candidate=" ".join(claims[::(-1 if order == 3 else 1)])))
    assert len(rows) == len({(r["question"], *r["docs"]) for r in rows}) == 100
    for i, r in enumerate(rows):
        mate = rows[i ^ 1]
        assert r["question"] == mate["question"] and r["target"] != mate["target"]
        assert sum(a != b for a, b in zip(r["docs"], mate["docs"])) == 1
    return rows


def regressions():
    """Live sentinels outside the score: two bad stops, obsolete data, and deferral."""
    import cross
    cases = cross.cases()
    rows = []
    for i, q in ((26, 2), (36, 3), (7, 0), (1, 2)):
        c = cases[i]
        docs = c["docs"][:]
        if i == 1:
            docs[1] += " These figures are provisional and may exclude returns."
        rows.append(dict(i=100+len(rows), family=dict(subject=c["name"]), task="regression",
                         question=c["questions"][q], docs=docs))
    return rows
