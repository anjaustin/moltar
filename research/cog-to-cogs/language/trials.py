"""Environment, stimuli and hidden scoring keys. This module never trains a model."""
from itertools import product
from pathlib import Path


def prose():
    root = Path(__file__).resolve().parents[2]/"colbert/knowledge"
    names = ("android_linux", "arm_architecture", "llm_quantization", "moltar", "vector_search")
    docs = {}
    for name in names:
        records = [s for s in (root/(name+".txt")).read_bytes().splitlines() if s]
        assert len(records) == 10
        for i, s in enumerate(records, 1):
            assert s == b" ".join(s.split()) and len(s.split()) > 8
            docs[name, i] = s
    assert len(set(docs.values())) == 50
    for fold in ("within", *names):
        test = {k:s for k, s in docs.items() if (k[1] > 8 if fold == "within" else k[0] == fold)}
        yield fold, [s for k, s in docs.items() if k not in test], test


def code(k):
    table = bytes(((2*k+1)*b+37*k) % 256 for b in range(256))
    assert len(set(table)) == 256
    return table


def gap(invert):
    for n, color in enumerate((b"red", b"blue")):
        stem = color+b" lights"
        verb = (b"flash", b"glow")[n ^ invert]
        yield color, stem, verb


SUBJECTS = ("pilot", "doctor", "singer", "painter", "guard", "farmer", "baker")
OTHERS = ("lamp", "window", "tree", "boat")


def sentence(i, n, other, m, construction, repetitions, invert):
    subject = SUBJECTS[i]+"s"*n
    middle = (" near the "+other+"s"*m)*repetitions
    prompt = "the "+subject+middle+(" often", " usually")[construction]
    ends = (("walks home", "walk home"), ("sings softly", "sing softly"))[construction]
    return prompt.encode(), (prompt+" "+ends[n ^ invert]).encode(), (prompt+" "+ends[1 ^ n ^ invert]).encode()


def agreement(invert):
    lessons = []
    for i, n, d, m, c in product(range(6), range(2), range(4), range(2), range(2)):
        if (c == 0 or i < 4) and d != i % 4:
            lessons.append(sentence(i, n, OTHERS[d], m, c, 1, invert)[1])
    assert len(set(lessons)) == len(lessons) == 120
    return lessons


def agreement_probes(invert):
    for reps, i, d, m, c in product((1, 2, 8, 64), range(6), range(4), range(2), range(2)):
        if i >= 4 and c:
            kind = "construction"
        elif d == i % 4:
            kind = "combination"
        else:
            continue
        yield kind, reps, [sentence(i, n, OTHERS[d], m, c, reps, invert) for n in range(2)]
    for d, m, c in product(range(4), range(2), range(2)):
        yield "unseen", 1, [sentence(6, n, OTHERS[d], m, c, 1, invert) for n in range(2)]
    for i, j, c in product(range(4), range(4), range(2)):
        if i != j:
            yield "roles", 1, [sentence(i, 0, SUBJECTS[j], 1, c, 1, invert),
                               sentence(j, 1, SUBJECTS[i], 0, c, 1, invert)]


COLORS = "red blue green white gold pink amber violet silver orange".split()
ROOMS = "hall kitchen lounge study bedroom office nursery pantry attic basement".split()
POWER = ("off", "on")
ORDERS = {
    "separated":"set the {color} lamp in my {room} to {power}",
    "adjacent":"set the {color} {room} lamp to {power}",
    "reordered":"in my {room} set the {color} lamp to {power}",
    "shared":"set the {color} lamp in the {room} to {power}",
}
ALL = (1 << 100)-1


def sentence_for(order, i, j, bit):
    return ORDERS[order].format(color=COLORS[i], room=ROOMS[j], power=POWER[bit]).encode()


def goals(training):
    return [(i, j, bit) for i, j, bit in product(range(10), range(10), range(2))
            if ((j-i) % 10 < 5) == training]


def receiver(order, remap):
    """All valid sentences and their actual addresses. Private to the room."""
    table = {}
    for i, j, b in product(range(10), range(10), range(2)):
        dest = ((i+3) % 10, (j+3) % 10, 1-b) if remap else (i, j, b)
        table[sentence_for(order, i, j, b)] = dest
    assert len(table) == len(set(table.values())) == 200
    return table


def execute(listener, initial, text):
    if text not in listener:
        return initial
    i, j, b = listener[text]
    bit = 1 << (10*i+j)
    return initial | bit if b else initial & ~bit


def change(before, after):
    delta = before ^ after
    assert delta and delta & (delta-1) == 0
    pos = delta.bit_length()-1
    return pos//10, pos % 10, (after >> pos) & 1


def encode(kind, goal):
    i, j, b = goal
    if kind in ("opaque", "twice"):
        return 1 << ((37*(20*i+2*j+b)+17) % 200)
    if kind == "lamp":
        return (1 << (10*i+j)) | (1 << (100+b))
    # One fixed permutation. Neither word indices nor channel labels are delivered.
    return sum(1 << ((7*x+5) % 22) for x in (i, 10+j, 20+b))


def room(order, kind):
    original = receiver(order, kind == "remap")
    final = receiver(order, kind in ("remap", "surprise"))
    lessons = []
    for record in goals(True):
        text = sentence_for(order, *record)
        before = 0 if original[text][2] else ALL
        after = execute(original, before, text)
        i, j, b = change(before, after)
        assert (i, j, b) == original[text]
        observed = encode(kind, (i, j, 1-b if kind == "reversed" else b))
        lessons.append((text, 0 if kind == "silent" else observed))
    ports = {"opaque":200, "twice":200, "lamp":102}.get(kind, 22)
    if kind == "twice":
        lessons *= 2
    if kind == "backwards":
        lessons.reverse()
    assert len({s for s, _ in lessons}) == 100
    assert {original[s] for s, _ in lessons} == set(goals(True))
    assert {final[s] for s, _ in lessons} == set(goals(True))
    return lessons, ports, final
