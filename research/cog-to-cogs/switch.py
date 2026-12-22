"""Construct a metamorphic test from one supported question and two plain texts."""
import re
import relation


def exchange(text, match, a, b):
    return (text[:match.start(a)] + match[b] + text[match.end(a):match.start(b)] +
            match[a] + text[match.end(b):])


def transform(question, rule, fact):
    name = r"([A-Z][a-z]+)"
    if question == "Which language is today's tour in?":
        r = re.fullmatch(rf"The tour is given in {name} on (even|odd) dates and {name} on (even|odd) dates\.",rule)
        f = re.fullmatch(r"Today is ([12][0-9]) June\.",fact)
        if not r or not f or r[2] == r[4]:
            return None
        changed = f"Today is {int(f[1])+1} June."
        a,b = 1,3
    elif question == "What is the destination of the bus leaving first?":
        r = re.fullmatch(rf"Bus ([A-Z]) goes to {name}, and bus ([A-Z]) goes to {name}\.",rule)
        f = re.fullmatch(r"On today's schedule ([A-Z]) leaves at 09:([0-5]\d) and ([A-Z]) at 09:([0-5]\d)\.",fact)
        if not r or not f or r[1] == r[3] or (r[1],r[3]) != (f[1],f[3]) or f[2] == f[4]:
            return None
        changed = exchange(fact,f,2,4)
        a,b = 2,4
    elif question == "Who is the courier?":
        r = re.fullmatch(rf"The ([a-z]+) badge belongs to {name} and the ([a-z]+) badge belongs to {name}\.",rule)
        f = re.fullmatch(r"The courier wears the ([a-z]+) badge\.",fact)
        if not r or not f or r[1] == r[3] or f[1] not in (r[1],r[3]):
            return None
        other = r[3] if f[1] == r[1] else r[1]
        changed = f"The courier wears the {other} badge."
        a,b = 2,4
    else:
        return None
    if r[a] == r[b]:
        return None
    return sorted([r[a],r[b]]), changed, exchange(rule,r,a,b)


def construct(question, docs):
    if len(docs) != 2 or any(not s.isascii() for s in docs):
        return None
    for i in (0,1):
        rule, fact = docs[i], docs[1-i]
        match = transform(question,rule,fact)
        if match:
            names, changed, swapped = match
            views = [[rule,fact], [rule,changed], [swapped,fact], [swapped,changed]]
            return names, [pair[::-1] if i else pair for pair in views]
    return None


def monitor(names, replies, literal=False):
    if len(replies) != 4:
        raise ValueError("Expected one original and three completed probes")
    values = replies if literal else [relation.decision(s,names) for s in replies]
    checks = [relation.compare(values[0], values[j], j != 3) for j in (1,2,3)]
    if "collapsed" in checks or "unstable" in checks:
        state = "flag"
    elif "defer" in checks:
        state = "defer"
    else:
        state = "consistent"
    return dict(values=values, checks=checks, state=state)
