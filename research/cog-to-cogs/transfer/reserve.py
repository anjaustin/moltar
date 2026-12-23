"""Reserve external examples by content hash before developing the reader.

Facebook bAbI v1.2, CC BY 3.0. Drop line numbers, earlier QA and gold
support annotations. Retain the ordered story in a single passage.
"""
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

URL = "https://s3.amazonaws.com/text-datasets/babi_tasks_1-20_v1-2.tar.gz"
SHA = "84f5296ab9a1ad0dc9464e08c491d65cd08830fca3acae9ab86f75e0fb81573c"
ROOMS = ("garden", "kitchen", "hallway", "bedroom", "office", "bathroom")
TASKS = (1, 2, 6, 11, 12, 13)
HERE = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def stories(path):
    assert sha(path) == SHA
    with tarfile.open(path) as archive:
        for member in archive:
            m = re.fullmatch(r"tasks_1-20_v1-2/en/qa(\d+)_.*_test.txt", member.name)
            if not m or int(m[1]) not in TASKS:
                continue
            for i, line in enumerate(archive.extractfile(member).read().decode().splitlines()):
                n, content = line.split(" ", 1)
                if n == "1":
                    facts = []
                if "\t" not in content:
                    facts.append(content.strip())
                    continue
                q, target, _ = content.split("\t")
                yield dict(task=int(m[1]), line=i+1, question=q.strip(), target=target,
                           story=" ".join(facts))


def edit(row):
    # Keep the names fixed. Swap two rooms everywhere in the story. For
    # yes/no invert the question by using the last stated location or a
    # different one, leaving all facts fixed.
    question, answer = row["question"], row["target"]
    if row["task"] == 6:
        name, old = re.fullmatch(r"Is (\w+) in the (\w+)\?", question).groups()
        room = re.findall(rf"\b{name} [^.]*? to the (\w+)\.", row["story"])[-1]
        assert (room == old) == (answer == "yes")
        new = room if room != old else ROOMS[(ROOMS.index(old)+1) % len(ROOMS)]
        return dict(row, question=f"Is {name} in the {new}?", target="no" if room == old else "yes")
    other = ROOMS[(ROOMS.index(answer)+1) % len(ROOMS)]
    swap = {other: answer, answer: other}
    story = re.sub(rf"\b({other}|{answer})\b", lambda m: swap[m[1]], row["story"])
    assert story != row["story"]
    return dict(row, story=story, target=other)


def selection(rows):
    pairs = []
    for task in (1, 2, 6, 11, 13):
        choices = [r for r in rows if r["task"] == task]
        assert len(choices) == 1000
        choices.sort(key=lambda r: hashlib.sha256((r["question"]+"\0"+r["story"]).encode()).digest())
        for r in choices[:10]:
            pairs.extend([r, edit(r)])
    assert len({(r["question"], r["story"]) for r in pairs}) == 100
    return pairs


def encode(rows):
    return b"".join((json.dumps(r, separators=(",", ":"), sort_keys=True)+"\n").encode() for r in rows)


if __name__ == "__main__":
    assert __debug__
    action, path, directory = sys.argv[1:]
    out = Path(directory)
    rows = sorted(stories(Path(path)), key=lambda r: (r["task"],r["line"]))
    assert len(rows) == 6000
    files = {"external.jsonl": encode(rows), "sample.jsonl": encode(selection(rows))}
    files["reserve.lock"] = encode([{**{name: hashlib.sha256(data).hexdigest() for name,data in files.items()},
                                     "archive": SHA, "reserve.py": sha(Path(__file__)),
                                     "PLAN.md": sha(HERE/"PLAN.md")}])
    if action == "reserve":
        out.mkdir(parents=True)
        for k,v in files.items():
            with (out/k).open("xb") as f:
                f.write(v)
    assert action in ("reserve","check") and all((out/k).read_bytes() == v for k,v in files.items())
    print(sha(out/"reserve.lock"))
