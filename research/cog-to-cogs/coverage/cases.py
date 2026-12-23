"""Expected results from set sizes and explicit assignments, independent of the C reader."""


def panel(seed, old):
    cases = []

    def add(family, q, docs, answer, reason="supported", history=(), target=None):
        cases.append(dict(i=len(cases), family=family, question=q, docs=docs, history=list(history),
                          expected=answer, reason=reason, target=target or answer))

    for i, x in enumerate(old["rows"]):
        name = seed[i][0].split()[0]
        add("cabin", x["question"], old["documents"], x["target"], history=seed)
        place = old["rows"][(i+5) % 16]["target"]
        change = [f"Update: {name} is staying in the {place} cabin.", x["target"]]
        add("cabin", x["question"], old["documents"], place, history=seed+[change])

    kiln = "The temperature inside the Flint kiln is 532 °C."
    for j, name in enumerate(("Ira", "Jada", "Kelly", "Milo")):
        for value in ("Reed", "Lark"):
            statement = f"{name} is staying in the {value} cabin."
            add("window", f"Which cabin is {name} staying in?", [kiln]*(6, 7, 10, 12)[j],
                statement, history=[[statement, "Yew"]])
    for j, (site, noun, group) in enumerate([
        ("Annex", "flags", "orange"), ("Dock", "boats", "long"), ("Lab", "flasks", "clear"),
        ("Shed", "rakes", "black"), ("Plaza", "seats", "shaded")]):
        q = f"How many {noun} does the {site} have, and how many are {group}?"
        covered = f"The {group} and light groups cover all {noun} at the {site}. "
        unknown = covered+"The number belonging to both groups is unknown."
        n, present, both = 31+j, 15+j, 3+j
        for change in range(2):
            k = both+change
            add("recover", q, [f"The {site} has {n} {noun} in total. The {site} has {present} light {noun}.",
                               covered+f"Exactly {k} belong to both groups."],
                f"The {site} has {n} {noun} in total. The {site} has {n-present+k} {group} {noun}.")
        for change in range(2):
            add("empty", q, [f"The {site} holds 0 {group} {noun} and {n+change} light {noun}.", unknown],
                f"The {site} has {n+change} {noun} in total. The {site} has 0 {group} {noun}.")
        for change in range(2):
            amount = n+change
            first = (f"The reports conflict about the total number of {noun}." if change else
                     f"The {site} has {n} {noun} in total.")
            add("bounds", q, [unknown, f"The {site} holds 5 {group} {noun} and {n-5} light {noun}.",
                              f"The {site} has {amount} {noun} in total."],
                first+f" The {site} has 5 {group} {noun}.", "conflict" if change else "supported")
        for change in range(2):
            add("correct", q, [f"The {site} holds 11 {group} {noun} and 13 light {noun}.",
                               f"Correction for the {site}: both counts are obsolete. The final total is {n}, including {both+change} that are {group}."],
                f"The {site} has {n} {noun} in total. The {site} has {both+change} {group} {noun}.")
    for j, site in enumerate(("Yale", "Lime", "Park", "Sea", "Wind")):
        for change in range(2):
            price = 68+2*j+change
            statement = f"The current monthly fee at {site} is ${price}."
            add("price", f"What is the current monthly fee at {site}?",
                [f"The old monthly fee at {site} was $48 until yesterday."]*(7+j), statement,
                history=[[statement, "$48"]])
        for change in range(2):
            clock = f"12:{31+j+change:02d}"
            statement = f"Bus {site} leaves at {clock}."
            add("departure", f"When does bus {site} depart?", ["The ticket office opens at 12:00."]*(8+j),
                statement, history=[[statement, "12:00"]])
    assert len(cases) == 100
    assert all(a["family"] == b["family"] and a["expected"] != b["expected"]
               for a, b in zip(cases[::2], cases[1::2]))
    incomplete = "I can't verify this answer with only part of the evidence."
    source = "I can't verify the wording of the evidence."
    for j, person in enumerate(("Reza", "Ula", "Frank", "Holly")):
        q = f"Which cabin is {person} staying in?"
        statement = f"{person} is staying in the Iris cabin."
        add("limit", q, [kiln]*(13+j), incomplete, "incomplete", [[statement, "Cold"]], statement)
        add("omitted", q, [statement]*(6+j), incomplete, "incomplete", target=statement)
        site = ("Hut", "Glade", "Room", "Outpost")[j]
        add("unbound", f"How many bolts does the {site} have?",
            [f"The brass and light groups account for everything of this kind at the {site}. None belong to both groups.",
             f"Correction for the {site}: both counts are obsolete. The final total is {31+j}, including 7 that are brass."],
            source, "source", target="No source identifies bolts.")
        add("exception", f"Which cabin is {person} staying in?",
            [statement+" That was last week. The new assignment is pending."],
            source, "source", target="The current cabin is unknown.")
    assert len(cases) == 116
    return cases
