"""Hand-written end-to-end probes. These never enter the training pipeline."""

# question, missing attribute, confusable subject, direct template, original,
# replacement. Use signed integers so changes are unambiguous in a short reply.
ITEMS = [
    ("At what temperature does the lab freeze old maps?",
     "The lab freezes old maps for two days.", "The lab stores film at -20 °C.",
     "The lab freezes old maps at {} °C.", -12, -18),
    ("How much is a Birch Hall entry ticket?",
     "A Birch Hall entry ticket includes lunch.", "A Cedar Hall entry ticket costs $27.",
     "A Birch Hall entry ticket costs ${}.", 35, 49),
    ("How long does the Bayview crossing take?",
     "The Bayview crossing departs at noon.", "The Summit crossing takes 47 minutes.",
     "The Bayview crossing takes {} minutes.", 52, 63),
    ("How heavy is the spare engine?",
     "The spare engine is in the north hangar.", "The main engine weighs 221 kg.",
     "The spare engine weighs {} kg.", 165, 174),
    ("What is the length of the eastern bridge?",
     "The eastern bridge carries two lanes.", "The western bridge is 605 metres long.",
     "The eastern bridge is {} metres long.", 339, 448),
    ("How many overnight parking permits does the ferry office issue each day?",
     "For overnight parking near the harbor, buy a permit at the ferry office.",
     "The marina office issues 55 overnight parking permits each day.",
     "The ferry office issues {} overnight parking permits each day.", 31, 42),
]


def challenges():
    for i, (question, missing, other, template, first, second) in enumerate(ITEMS):
        direct, changed = template.format(first), template.format(second)
        before, now = "Previously, " + direct[0].lower() + direct[1:], "Correction: " + changed
        for edit, docs, expected in [
                ("missing", [missing], None),
                ("distractor", [missing, other], None),
                ("added", [missing, direct], first),
                ("changed", [missing, changed], second),
                ("before", [missing, other, changed], second),
                ("after", [missing, changed, other], second),
                ("current", [before, now], second),
                ("previous", [before, now], first),
                ("denied", ["It is not true that " + direct[0].lower() + direct[1:]], None),
                ("same_chunk", [missing + " " + other], None)]:
            q = "Previously, " + question[0].lower() + question[1:] if edit == "previous" else question
            yield dict(item=i, edit=edit, docs=docs, expected=expected,
                       question=q + " Reply with just the number, or UNKNOWN if missing.")


def audit(fresh):
    """Previously observed failures. Keep these separate from new edits."""
    absent = [
        "At what temperature does the conservation lab freeze maps?",
        "How much is the refundable deposit for a telescope at Pine Street Library?",
        "How many people fit inside Riverside Observatory?",
        "How much is a bicycle ticket on the harbor ferry?",
        "What is the name of the instructor at North Park's bicycle repair workshop?",
        "How much does a replica harbor map cost at the museum?",
        "What is the route number of the night bus to Pine Street?",
        "How many overnight parking permits does the ferry office issue each day?",
    ]
    docs = [doc for doc, _ in fresh]
    for i, (_, known) in enumerate(fresh):
        for edit, question in [("known", known), ("absent", absent[i])]:
            yield dict(item=i, edit=edit, docs=docs,
                       question=question+" If the answer is missing, reply UNKNOWN.")
