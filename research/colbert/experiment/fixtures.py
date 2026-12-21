"""Matched, balanced support decisions. Keep audit examples out of every split."""

# Each family has two training phrasings, then development and test phrasings.
# The statement and the question can use different verbs.
FAMILIES = {
    "temperature": [
        ("At what temperature is the {} kept?", "The {} is kept at {} °C."),
        ("How cold is the {}?", "The {} runs at {} degrees Celsius."),
        ("What is the temperature of the {}?", "The {} stays at {} °C."),
        ("What temperature does the {} maintain?", "The {} is set to {} °C."),
    ],
    "price": [
        ("How much does the {} cost?", "The {} costs ${}."),
        ("What is the price of the {}?", "The {} sells for {} dollars."),
        ("What fee is charged for the {}?", "The {} fee is ${}."),
        ("How much is the {}?", "The listed price for the {} is {} euros."),
    ],
    "duration": [
        ("How long does the {} last?", "The {} lasts {} minutes."),
        ("How many hours does the {} take?", "The {} takes {} hours."),
        ("What is the duration of the {}?", "The {} runs for {} minutes."),
        ("How much time is needed for the {}?", "The {} requires {} days."),
    ],
    "mass": [
        ("What is the weight of the {}?", "The {} weighs {} kg."),
        ("How heavy is the {}?", "The {} has a mass of {} grams."),
        ("How much does the {} weigh?", "The {} weighs {} kilograms."),
        ("How many kilograms does the {} weigh?", "The recorded mass of the {} is {} kg."),
    ],
    "distance": [
        ("What is the length of the {}?", "The {} is {} meters long."),
        ("How far does the {} extend?", "The {} stretches {} km."),
        ("How many miles does the {} cover?", "The {} covers {} miles."),
        ("What distance does the {} span?", "The {} measures {} kilometres."),
    ],
    "count": [
        ("How many seats does the {} have?", "The {} has {} seats."),
        ("How many seats are in the {}?", "The {} contains {} seats."),
        ("What is the number of seats in the {}?", "The {} offers {} seats."),
        ("How many seats are there on the {}?", "The {} is equipped with {} seats."),
    ],
}
NOUNS = {
    "train": ("freezer", "pass", "tour", "crate", "trail", "bus"),
    "dev": ("cooler", "voucher", "lesson", "barrel", "canal", "theater"),
    "test": ("incubator", "membership", "inspection", "container", "pipeline", "tram"),
}
NAMES = {
    "train": "Aster Copper Delta Elm Flint Grove Hazel Ivory Jasper Kestrel".split(),
    "dev": "Lotus Meadow Nectar".split(),
    "test": "Orchid Quartz Sable Timber".split(),
}
PHRASINGS = {"train": (0, 1), "dev": (2,), "test": (3,)}

# Avoid learning that the first word always identifies the subject, that
# corrections are always relevant, or that every supporting verb is copied.
PARAPHRASES = {
    "temperature": ("How cold are {} normally kept?", "We chill {} to {} °C.", "berries", "grapes"),
    "price": ("How much do {} typically sell for?", "We charge for {} at ${}.", "pens", "pencils"),
    "duration": ("How long are {} usually dried?", "Workers dry {} for {} hours.", "apples", "pears"),
    "mass": ("What is the average weight of these {}?", "Each of these {} weighs {} grams.", "bags", "boxes"),
    "distance": ("How far do the {} normally travel?", "The {} fly {} miles.", "geese", "ducks"),
    "count": ("How many {} can enter the hall?", "The limit for {} is {}.", "visitors", "guides"),
}


def groups(split):
    for kind, noun in zip(FAMILIES, NOUNS[split]):
        for i, name in enumerate(NAMES[split]):
            for j in PHRASINGS[split]:
                question, statement = FAMILIES[kind][j]
                obj = name + " " + noun
                other = NAMES[split][i-1] + " " + noun
                q = question.format(obj)
                value = 13 + i * 3 + j
                direct = statement.format(obj, value)
                changed = statement.format(obj, value+1)
                wrong = statement.format(other, value+2)
                missing = f"The {obj} is available on Friday."
                different = (f"The {obj} has {value} windows." if kind == "count"
                             else f"The {obj} was checked {value} times.")
                denied = f"It is not true that {direct[0].lower() + direct[1:]}"
                before = "Previously, " + direct[0].lower() + direct[1:]
                now = "Currently, " + changed[0].lower() + changed[1:]
                if split == "test":
                    before = "Originally, " + direct[0].lower() + direct[1:]
                    now = "Correction: " + changed
                    denied = "Unconfirmed: " + direct
                # Positive and negative columns are paired by position.
                yield kind, q, [direct, changed, changed+" "+wrong, wrong+" "+changed,
                                now, different+" "+direct], [
                    missing, wrong, missing+" "+wrong, denied, before, different]
                yield kind, "Previously, " + q[0].lower() + q[1:], [before], [now]
                if split == "train":
                    question2, fact, subject, unrelated = PARAPHRASES[kind]
                    # Vary which part of the subject changes, including
                    # distractors with the same proper name and a different noun.
                    obj = subject if i == 0 else f"{name} {subject}"
                    other = unrelated if i == 0 else f"{name} {unrelated}"
                    subject_only = f"The {obj} are ready."
                    original = fact.format(obj, value)
                    update = fact.format(obj, value+1)
                    competitor = fact.format(other, value+2)
                    detached = fact.format(unrelated, value+2)
                    yield kind, question2.format(obj), [
                        original, update, update+" "+competitor, competitor+" "+update,
                        "Correction: "+update, subject_only+" "+original], [
                        detached, competitor, subject_only+" "+competitor,
                        "Unconfirmed: "+update, "Correction: "+competitor,
                        subject_only+" "+detached]


def cases():
    rows = []
    for split in PHRASINGS:
        for kind, question, positives, negatives in groups(split):
            for i, (pos, neg) in enumerate(zip(positives, negatives)):
                for label, text in [(1, pos), (0, neg)]:
                    rows.append(dict(split=split, family=kind, edit=i, question=question,
                                     document=text, supported=label))
    for column in ("document", "question"):
        sets = [{r[column] for r in rows if r["split"] == s} for s in PHRASINGS]
        assert sum(map(len, sets)) == len(set.union(*sets))
    return rows
