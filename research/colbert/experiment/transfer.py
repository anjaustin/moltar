"""Paired questions written after freezing the second scorer and chat policy.

Keep the question, generic background and units fixed. Only the applicability
of the second fact changes. Alternate document order across subjects.
"""

# Question, background, applicable fact, inapplicable fact, expected integer.
ITEMS = [
    ("What temperature should I set for baking the rye loaf?",
     "The rye loaf needs 40 minutes in the oven.",
     "For the rye loaf, preheat the oven to 210 °C.",
     "For the oat loaf, preheat the oven to 210 °C.", 210),
    ("How cold is the sample cabinet?",
     "The sample cabinet gets inspected every month.",
     "A thermometer inside the sample cabinet reads -7 °C.",
     "A thermometer next to the sample cabinet reads -7 °C.", -7),
    ("How much is a weekday canoe rental?",
     "Weekday canoe rentals include life jackets.",
     "Renting a canoe on weekdays costs $23.",
     "Renting a canoe on weekends costs $23.", 23),
    ("What is the registration fee for the pottery class?",
     "The pottery class has room for 12 students.",
     "The pottery class charges 46 euros for registration.",
     "The pottery class charges 46 euros for supplies.", 46),
    ("How long must the soup simmer?",
     "Stir the soup occasionally.",
     "Simmer the soup for 26 minutes over low heat.",
     "Cool the soup for 26 minutes after simmering.", 26),
    ("How many days does it take to process a renewal?",
     "Renewal applications are accepted online.",
     "Processing a renewal takes 11 days.",
     "Submit the renewal 11 days before the deadline.", 11),
    ("How heavy is the empty suitcase?",
     "The suitcase has a hard shell and four wheels.",
     "The suitcase weighs 4 kg when empty.",
     "The suitcase weighs 4 kg when packed.", 4),
    ("What is the weight of the brass fitting?",
     "The brass fitting connects the two pipes.",
     "The brass fitting weighs 76 grams.",
     "The copper fitting weighs 76 grams.", 76),
    ("How far is it from the lodge to the waterfall?",
     "The lodge and waterfall are both on the green route.",
     "Walk 13 km from the lodge to reach the waterfall.",
     "Walk 13 km from the lodge to reach the lookout.", 13),
    ("What is the length of the new runway?",
     "The new runway opened in June.",
     "The new runway is 1850 metres long.",
     "The old runway is 1850 metres long.", 1850),
    ("How many sockets are on the rear panel?",
     "The rear panel is removable.",
     "There are 8 sockets on the rear panel.",
     "There are 8 switches on the rear panel.", 8),
    ("How many books can an adult borrow?",
     "Every adult needs a valid library card to borrow books.",
     "The borrowing limit for adults is 15 books.",
     "The borrowing limit for children is 15 books.", 15),
]


def trials():
    for i, (q, background, yes, no, value) in enumerate(ITEMS):
        for edit, fact, expected in (("present", yes, value), ("absent", no, None)):
            docs = [background, fact] if i % 2 == 0 else [fact, background]
            yield dict(item=i, edit=edit, docs=docs, expected=expected,
                       question=q + " Give only the number. If it isn't stated, reply UNKNOWN.")
