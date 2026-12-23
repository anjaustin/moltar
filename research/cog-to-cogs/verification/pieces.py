"""Check every recorded prompt and draft, including the identity of EOG."""
import json
from pathlib import Path
import subprocess as sp
import sys

from audit import HERE, RAW, read


def prompt(c, reply):
    text = ("<|im_start|>system\nYou are Moltar, a concise and accurate AI assistant. "
            "Answer based on the provided reference information when available. "
            "If the reference does not answer the question, say so. Do not make up facts.<|im_end|>\n")
    for j in reply["history_ids"]:
        q, a = c["history"][j]
        text += f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"
    text += "<|im_start|>user\n"
    docs = [c["docs"][j] for j in reply["passage_ids"]]
    if not docs and len(c["history"]) == 1:
        docs = [c["history"][0][0]]
    if docs:
        text += "Context:\n"+"\n".join(docs)+"\n\nQuestion: "+c["question"]+"\nAnswer using only the context. Be concise."
    else:
        text += c["question"]
    return (text+"<|im_end|>\n<|im_start|>assistant\n").encode()


def check():
    cases = read(RAW/"freeze.json")["panel"]
    traces, ids = [], set()
    for c in cases:
        for platform in ("host", "phone"):
            for arm in ("shadow", "stream", "json"):
                row = read(RAW/platform/f"{c['i']}-{arm}.json")
                t = row["trace"]
                traces.append((t, prompt(c, row["reply"])))
                ids.update(t["prompt"]+t["ids"])
    table = HERE/"pieces.tsv"
    if len(sys.argv) == 3:
        binary, checkpoint = sys.argv[1:]
        result = sp.run([binary, checkpoint], input=" ".join(map(str, sorted(ids))).encode(),
                        capture_output=True, check=True)
        with table.open("xb") as f:
            f.write(result.stdout.replace(b" ", b"\t"))
    tokens = {}
    ends = set()
    for line in table.read_text().splitlines():
        i, is_end, data = line.split("\t")
        tokens[int(i)] = bytes.fromhex(data)
        if int(is_end):
            ends.add(int(i))
    assert tokens.keys() == ids and ends == {7}
    for t, expected in traces:
        assert t["prompt"][0] == 1
        assert b"".join(tokens[k] for k in t["prompt"][1:]) == expected
        assert t["ids"][-1] in ends and not ends.intersection(t["ids"][:-1])
        assert b"".join(tokens[k] for k in t["ids"][:-1]).hex() == t["draft"]
    print(len(tokens), "distinct pieces;", len(traces), "exact prompts and natural drafts")


if __name__ == "__main__":
    assert __debug__
    check()
