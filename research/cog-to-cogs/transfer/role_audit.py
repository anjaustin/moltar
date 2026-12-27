"""Opt-in external controls. See REPRODUCE.md for the pinned inputs and scope."""
import argparse
from collections import Counter, defaultdict
import csv
import ctypes as ct
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile


def swaps(path):
    """Preserve every HANS subject/object swap. Count the hypothesis subject."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "c55b62feef9913070e88f38938dc2492018c945ac81f70139346472494124e79")
    with path.open(encoding="utf-8") as src:
        for row in csv.DictReader(src, delimiter="\t"):
            if row["subcase"] != "ln_subject/object_swap":
                continue
            assert row["gold_label"] == "non-entailment"
            _, noun, verb, _, obj, _ = row["sentence2"].split()
            assert row["sentence1"].split() == ["The", obj, verb, "the", noun, "."]
            assert row["sentence2"].split() == ["The", noun, verb, "the", obj, "."]
            if f"(NN {noun})" in row["sentence2_parse"]:
                noun = noun[:-1] + "ies" if noun.endswith("ry") else noun + "s"
            else:
                assert f"(NNS {noun})" in row["sentence2_parse"]
            q = f"How many {noun} {verb} the {obj}?"
            yield row["pairID"], q, f"4 {noun} {verb} the {obj}.", f"The {obj} {verb} 4 {noun}."


def categories(path):
    """All single-word WordNet hand tools, and foods with no tool sense."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "cbda5ea6eef7f36a97a43d4a75f85e07fccbb4f23657d27b4ccbc93e2646ab59")
    words, children, food = {}, defaultdict(set), set()
    with zipfile.ZipFile(path) as z:
        for line in z.read("wordnet/data.noun").decode().splitlines():
            if line.startswith(" "):
                continue
            fields = line.split("|")[0].split()
            synset, category = fields[:2]
            end = 4 + 2 * int(fields[3], 16)
            words[synset] = {w for w in fields[4:end:2] if re.fullmatch("[a-z]{1,31}", w)}
            if category == "13":
                food.update(words[synset])
            for k in range(end + 1, end + 1 + 4 * int(fields[end]), 4):
                if fields[k] == "@":
                    children[fields[k+1]].add(synset)

    def descendants(root):
        stack, seen, result = [root], set(), set()
        while stack:
            current = stack.pop()
            if current not in seen:
                seen.add(current)
                result.update(words[current])
                stack.extend(children[current])
        return seen, result

    _, hand = descendants("03489162")  # hand_tool.n.01
    synsets, tools = descendants("04451818")  # tool.n.01
    other = {w for key in words.keys() - synsets for w in words[key]}
    header = Path(__file__).resolve().parents[2] / "memory/wordnet_tools.h"
    assert re.findall('"([a-z]+)"', header.read_text()) == sorted(tools - other)
    return {"hand_tool": hand, "food": food - tools - hand}


def things(path):
    """Include all tool and food rows, even multiword labels outside the grammar."""
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "968d45a1a2fb8def83b33661031a1c473a61a8fe208c8c0af3474784c6bbcd95")
    with path.open(encoding="utf-8") as src:
        rows = list(csv.DictReader(src, delimiter="\t"))
    groups = {"things_"+key: [row["Word"] for row in rows if row[key] == "1"]
              for key in ("tool", "food")}
    assert len(groups["things_tool"]) == 107 and len(groups["things_food"]) == 295
    return groups


def aligned(library, pairs, features):
    """Use the public score and guard API on the frozen encoder's actual vectors."""
    lib = ct.CDLL(str(library.resolve()))
    lib.mev_score.argtypes = [ct.c_int, ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_int32)]
    lib.mev_decide_guarded.argtypes = [ct.c_int, ct.c_char_p, ct.POINTER(ct.c_char_p),
                                      ct.POINTER(ct.c_int32), ct.c_size_t, ct.POINTER(ct.c_size_t)]
    with features.open() as src:
        assert next(src).strip() == "a39bcd6e1a98e506"
        for (q, doc), line in zip(pairs, src, strict=True):
            values = list(map(float, line.split()[1:]))
            assert len(values) == 18
            margin, selected = ct.c_int32(), ct.c_size_t(-1)
            assert lib.mev_score(1, (ct.c_double * 18)(*values), 18, ct.byref(margin)) == 1
            action = lib.mev_decide_guarded(1, q.encode(), (ct.c_char_p * 1)(doc.encode()),
                                            ct.byref(margin), 1, ct.byref(selected))
            assert selected.value == (0 if action == 4 else ct.c_size_t(-1).value)
            yield margin.value, {2: "abstain", 3: "defer", 4: "select"}[action]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hans", type=Path)
    parser.add_argument("--pairs", action="store_true", help="emit TSV for evidence_pairs and exit")
    parser.add_argument("--wordnet", type=Path)
    parser.add_argument("--things", type=Path, help="separate THINGS category evaluation")
    parser.add_argument("--bin", type=Path, help="contains fact-tool, moltar-evidence and the shared library")
    parser.add_argument("--aligned", type=Path, help="optional output of evidence_pairs on this exact TSV")
    args = parser.parse_args()
    rows = list(swaps(args.hans))
    assert len(rows) == len({r[0] for r in rows}) == 1000
    pairs = [(q, text) for _, q, direct, reverse in rows for text in (direct, reverse)]
    tsv = "".join(f"{q}\t{doc}\n" for q, doc in pairs).encode()
    assert hashlib.sha256(tsv).hexdigest() == "1a93ae2508bef0476d8c14b520dbfe6a6bfa609f7657b848f9e814d4f6d98bda"
    if args.pairs:
        sys.stdout.buffer.write(tsv)
        return
    if not args.bin or not args.wordnet:
        parser.error("supply --bin and --wordnet or use --pairs")
    stats = defaultdict(Counter)
    digest = hashlib.sha256()

    def record(group, key, margin, decision):
        stats[group][decision] += 1
        digest.update(f"{group}\t{key}\t{margin}\t{decision}\n".encode())

    for i, (q, doc) in enumerate(pairs):
        result = json.loads(subprocess.check_output([args.bin/"moltar-evidence", "--guarded", q, doc]))
        assert result["decision"] in ("select", "abstain", "defer")
        assert result["selected"] == (0 if result["decision"] == "select" else None)
        record(("direct", "swapped")[i % 2], rows[i//2][0], result["margins"][0], result["decision"])
    if args.aligned:
        assert hashlib.sha256(args.aligned.read_bytes()).hexdigest() == (
            "3009469422b831509f910d6bae613eb364b55fc2d9f21e3356a23e9d82875ced")
        suffix = "dylib" if sys.platform == "darwin" else "so"
        lib = args.bin/f"libmoltar_evidence.{suffix}"
        for i, (margin, decision) in enumerate(aligned(lib, pairs, args.aligned)):
            key = rows[i//2][0]
            record(("aligned_direct", "aligned_swapped")[i % 2], key, margin, decision)
            record(("raw_direct", "raw_swapped")[i % 2], key, margin, "select" if margin > 2069 else "withhold")
    groups = categories(args.wordnet)
    if args.things:
        groups.update(things(args.things))
    for name, nouns in groups.items():
        for noun in sorted(nouns):
            partner = "hammer" if noun != "hammer" else "chisel"
            for a, b in ((noun, partner), (partner, noun)):
                q = "Which two tools did Ada check out?"
                text = f"Ada signed for a {a} and a {b} at noon."
                raw = subprocess.check_output([args.bin/"fact-tool", q, "", "d"+text], text=True)
                reason, action, mask, answer = raw.rstrip("\n").split("\t")
                if reason == "supported":
                    assert (action, mask, answer) == ("replace", "1", f"{a} and {b}")
                else:
                    assert (reason, action, mask) == ("source", "defer", "0")
                record(name, a+" "+b, mask, reason)
    print(json.dumps(dict(counts=stats, sha256=digest.hexdigest()), indent=2, sort_keys=True))


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run with assertions enabled.")
    main()
