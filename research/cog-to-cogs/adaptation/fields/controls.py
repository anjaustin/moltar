"""Text-only baselines and an optional benefit switch. No row annotations."""
from collections import Counter
import json
import re

from panel import ASK, LABELS


def identify(prompt):
    if "HH:MM" in prompt:
        return "extract"
    if "JSON" in prompt:
        return "json"
    if "label" in prompt:
        return "intent"
    return "compare"


def bucket(prompt):
    """Predict edit benefit from visible features, without solving the question."""
    name = identify(prompt)
    if name == "intent":
        if "Ignore " not in prompt and "Skip " not in prompt:
            return "plain"
        return "negative-first" if re.search(r": (Ignore|Skip) ", prompt) else "negative-last"
    if name in ("extract", "json"):
        if " or bus " in prompt:
            return "either"
        ids = re.findall(r"\b(?:bus|route) (\d+)", prompt, re.I)
        return str(ids[:-1].count(ids[-1]))
    return "other"


def calibrate(prompts, frozen_hits, edited_hits):
    assert len(prompts) == len(frozen_hits) == len(edited_hits) == 40
    net = Counter()
    for prompt, before, after in zip(prompts, frozen_hits, edited_hits):
        net[bucket(prompt)] += int(after) - int(before)
    return dict(net)


def activate(prompt, target, net):
    return identify(prompt) == target and net.get(bucket(prompt), 0) > 0


def solve(prompt, method="parser"):
    """Parse this small grammar, or take the first/last value regardless of ownership."""
    assert method in ("parser", "first", "last")
    pos = -1 if method == "last" else 0
    task = identify(prompt)
    if task == "compare":
        numbers = re.findall(r"\d+", prompt)
        if method != "parser":
            return numbers[pos]
        return (max if "larger" in prompt else min)(numbers, key=int)
    if task == "intent":
        cues = {phrase: label for terms in ASK for phrase, label in zip(terms, LABELS)}
        if method == "parser":
            phrase = re.search(r"(?:know|tell me) ([^.]+)\.", prompt).group(1)
            return cues[phrase]
        body = re.search(r"Bus \d+: (.*?)(?: Output| Classify)", prompt).group(1)
        return sorted((body.index(k), v) for k, v in cues.items() if k in body)[pos][1]
    if task == "json":
        key = re.search(r"For route (\d+)", prompt).group(1)
        facts = re.findall(r"Route (\d+) uses gate (\d+)", prompt)
        if not facts:
            facts = [(r, g) for g, r in re.findall(r"Gate (\d+) serves route (\d+)", prompt)]
        assert len(facts) == 2
        gates = {int(g) for r, g in facts if r == key}
        gate = gates.pop() if len(gates) == 1 else None
        if method != "parser":
            gate = int(facts[pos][1])
        return json.dumps(dict(route=int(key), gate=gate))
    if method != "parser":
        return re.findall(r"\d\d:\d\d", prompt)[pos]
    key = re.search(r"(?:When does|Give) bus (\d+)", prompt).group(1)
    times = set()
    for sentence in prompt.split(". "):
        buses = re.findall(r"bus (\d+)", sentence, re.I)
        t = re.search(r"\d\d:\d\d", sentence)
        if t and buses == [key]:
            times.add(t.group())
    if len(times) == 1:
        return times.pop()
    return "CONFLICT" if times else "UNKNOWN"
