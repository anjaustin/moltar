"""Full SQuAD 2.0 development split: a coverage audit of the frozen reader.

No sampling or training. Pass each question and its entire paragraph directly
to the same release story executable. Label bytes never enter the executable.
Replace TSV separators by spaces, preserving other whitespace and case.
Require one exact human reference for an answerable question. Count deferral
and missing information separately on both kinds. No credit for deferring an
answerable question. This measures reading with an oracle paragraph; it does
not measure retrieval or the generator. Keep the external split external.
"""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
DATA = "80a5225e94905956a6446d296ca1093975c4d3b3260f1d6c8f68bc2ab77182d8"
TRIAL = "de4ca1f3537d6ef6c9f6c813f7caf59668c2bd856c095260261f0839678e0d5f"
HERE = Path(__file__).resolve().parent


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_bytes())


def cases(data):
    for article in data["data"]:
        for paragraph in article["paragraphs"]:
            for q in paragraph["qas"]:
                labels = sorted(set(a["text"] for a in q["answers"]))
                assert q["is_impossible"] == (not labels)
                yield q["id"],q["question"],paragraph["context"],labels


def inputs(rows):
    def text(s):
        return s.replace("\t"," ").replace("\r"," ").replace("\n"," ")
    for _,q,p,_ in rows:
        line = (text(q)+"\t"+text(p)+"\n").encode()
        assert len(line) < 8192 and b"\0" not in line
        yield line


def score(rows, output):
    predictions = output.decode().splitlines()
    assert len(rows) == len(predictions) == len(set(x[0] for x in rows))
    counts = Counter()
    for (i,_,_,labels),line in zip(rows,predictions):
        reason,mask,answer = line.split("\t")
        result = ("exact" if answer in labels else "unsupported") if reason=="supported" else reason
        if reason == "supported":
            assert mask == "1"
        counts[bool(labels),result] += 1
    return counts


def save(p, data):
    with p.open("x") as f:
        json.dump(data,f,sort_keys=True,separators=(",",":"))
        f.write("\n")


if __name__ == "__main__":
    assert __debug__
    action,directory,dataset,*args = sys.argv[1:]
    raw,source = Path(directory),Path(dataset)
    freeze = raw.parent/"transfer/freeze.json"
    assert digest(source)==DATA and digest(freeze)==TRIAL
    rows = list(cases(load(source)))
    payload = b"".join(inputs(rows))
    meta = dict(source=digest(Path(__file__)),dataset=DATA,trial=TRIAL,rows=len(rows),
                input_sha256=hashlib.sha256(payload).hexdigest(),reader=load(freeze)["build"]["bin/stories"])
    if action == "run":
        reader = Path(args[0])
        assert digest(reader) == meta["reader"]
        raw.mkdir()
        save(raw/"freeze.json",dict(meta,utc=datetime.now(timezone.utc).isoformat()))
        with (raw/"output.tsv").open("xb") as f:
            subprocess.run([reader],input=payload,stdout=f,check=True)
        save(raw/"records.lock",{p.name:digest(p) for p in raw.iterdir()})
    else:
        assert action == "check"
    frozen = load(raw/"freeze.json")
    assert frozen == dict(meta,utc=frozen["utc"])
    assert load(raw/"records.lock") == {p.name:digest(p) for p in raw.iterdir() if p.name!="records.lock"}
    print(len(rows),score(rows,(raw/"output.tsv").read_bytes()),digest(raw/"records.lock"))
