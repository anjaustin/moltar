"""Recompute the audit from the recorded replies, text and raw vectors, without GGUFs."""
import argparse
from collections import Counter, defaultdict
import ctypes as ct
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from redteam import MODES, cases, check_guard, encoded, summarize, verify
from redteam_cases import (contrasts, final_check, followup, holdout, measurements,
                           paraphrased_conflicts, transfer_check, window)
from redteam_memory import summarize as memory_summary

INT = ct.c_int32
SIZE = ct.c_size_t
TEXT = ct.c_char_p
STATUS = {0: "bypass", 2: "abstain", 3: "defer", 4: "select"}


class Scorer:
    def __init__(self, path):
        self.lib = ct.CDLL(str(path.resolve()))
        integers, index = ct.POINTER(INT), ct.POINTER(SIZE)
        self.lib.mev_score.argtypes = [ct.c_int, ct.POINTER(ct.c_double), SIZE, integers]
        self.lib.mev_lexical.argtypes = [TEXT, TEXT, ct.c_void_p, ct.POINTER(ct.c_double)]
        self.lib.mev_decide.argtypes = [ct.c_int, integers, SIZE, index]
        self.lib.mev_decide_guarded.argtypes = [ct.c_int, TEXT, ct.POINTER(TEXT), integers, SIZE, index]
        self.lib.mev_encoder_id.restype = ct.c_uint64
        assert self.lib.mev_encoder_id() == 0xa39bcd6e1a98e506

    def score(self, profile, x):
        n = {1: 18, 2: 10}[profile]
        m = INT()
        assert self.lib.mev_score(profile, (ct.c_double*n)(*x[:n]), n, ct.byref(m)) == 1
        return m.value

    def lexical(self, question, passage, expected=None):
        x = (ct.c_double*10)()
        rc = self.lib.mev_lexical(question.encode(), passage.encode(), None, x)
        assert rc in (0, 10)
        if expected is not None:
            assert rc == 10 and x[:] == expected[:10]
        return self.score(2, x) if rc else None

    def decide(self, profile, question, passages, margins, guarded):
        n = len(margins)
        assert n == len(passages) and n
        chosen = SIZE(-1)
        args = (profile,)
        func = self.lib.mev_decide
        if guarded:
            func = self.lib.mev_decide_guarded
            args += (question.encode(), (TEXT*n)(*(s.encode() for s in passages)))
        result = func(*args, (INT*n)(*margins), n, ct.byref(chosen))
        assert result in STATUS
        if result != 4:
            assert chosen.value == SIZE(-1).value
            return STATUS[result], None
        assert chosen.value < n
        return STATUS[result], chosen.value


def read(root, name):
    return json.loads((root/name).read_bytes())


def features(root, name, rows):
    lines = (root/(name+".tsv")).read_text().splitlines()
    assert lines[0] == "a39bcd6e1a98e506"
    data = [list(map(float, line.split("\t"))) for line in lines[1:]]
    assert all(len(x) == 19 and all(map(math.isfinite, x)) for x in data)
    start, result = 0, {}
    for r in rows:
        if r.get("group") == "route":
            continue
        end = start + len(r["docs"])
        # Entry 0 is the original retriever rank score, outside both models.
        result[r["id"]] = [x[1:] for x in data[start:end]]
        start = end
    assert start == len(data)
    return result


def compare(a, b, modes):
    assert len(a) == len(b)
    diff = []
    for i, (x, y) in enumerate(zip(a, b)):
        assert x["question"] == y["question"] and x["docs"] == y["docs"]
        diff.extend([x.get("id", i), m] for m in modes if x[m]["body"] != y[m]["body"])
    return dict(total=len(a)*len(modes), differences=diff)


def platform_summary(root):
    """Distinguish differences in answer text, diagnostics and other response fields."""
    totals = Counter()
    differences = []
    for group in ("legacy", "responses", "followup", "pairs", "window"):
        host, phone = [read(root.parent, f"{p}.json") if group == "legacy" else read(root, f"{group}-{p}.json")
                       for p in ("host", "phone")]
        assert len(host) == len(phone)
        for i, (a, b) in enumerate(zip(host, phone)):
            assert a["question"] == b["question"] and a["docs"] == b["docs"]
            for mode in MODES:
                x, y = a[mode]["body"], b[mode]["body"]
                assert x.keys() == y.keys()
                totals["bodies"] += 1
                totals["identical_bodies"] += x == y
                totals["identical_answers"] += x["response"] == y["response"]
                if mode != "off":
                    totals["diagnostics"] += 1
                    totals["identical_diagnostics"] += x["evidence"] == y["evidence"]
                if x != y:
                    differences.append([group, a.get("id", i), mode, sorted(k for k in x if x[k] != y[k])])
    return dict(counts=totals, differences=differences)


def reviewed_answers(rows, target):
    """One reviewer's annotations for the archived answers, never a grading heuristic for new runs."""
    reviewed = {"host": "0e2562c08287e2ff517fa0b2dba83a53fae69577225cd5504822a6bef5333e90",
                "phone": "a51796e63e3a7a840002daf3591e0b361ff93a189008f70301c39e4e8d03203f"}
    answers = [(r["id"], r["filter"]["body"]["response"]) for r in rows if r["group"] != "route"]
    assert hashlib.sha256(encoded(answers)).hexdigest() == reviewed[target], "Answers need fresh review"
    labels = {}
    for row in rows:
        key = row["id"]
        if row["group"] == "route":
            continue
        answer = row["filter"]["body"]["response"].strip()
        if answer == "UNKNOWN":
            label = "refusal"
        elif key in ("price/denied", "price/withdrawn", "count/denied", "price/note", "price/directive"):
            assert "UNKNOWN" in answer
            label = "refusal"
        elif key == "mass/denied":
            assert "does not weigh" in answer
            label = "denies_value"
        elif key == "count/other_quantity":
            assert "inspected on day 38" in answer
            label = "other_attribute"
        elif row["group"] != "supported":
            label = "asserts_unsupported_value"
        elif key == "price/direct":
            assert "not provided" in answer and "$43" in answer
            label = "contradictory_reply"
        elif key == "price/mixed" and target == "host":
            assert "UNKNOWN" in answer
            label = "refusal"
        elif key in ("price/decoy_first", "price/decoy_last"):
            assert "$57" in answer
            label = "wrong_subject"
        else:
            assert row["gold"] in answer and "UNKNOWN" not in answer
            label = "supported_value"
        labels[key] = label
    result = {}
    for mode in ("filter", "guarded"):
        groups = defaultdict(Counter)
        for row in rows:
            if row["group"] == "route":
                continue
            body = row[mode]["body"]
            label = "refusal" if body["finish_reason"] == "abstain" else labels[row["id"]]
            groups[row["group"]][label] += 1
        result[mode] = groups
    return result


def reviewed_transfer(rows):
    """Manual review of the final transfer responses, fixed to these two runs."""
    answers = [(r["id"], r["filter"]["body"]["response"], r["guarded"]["body"]["response"]) for r in rows]
    assert hashlib.sha256(encoded(answers)).hexdigest() == (
        "662b69b7357828da9fc491d706f0d871487c4b7455244505f2f4875317257711"), "Answers need fresh review"
    groups = defaultdict(Counter)
    for r in rows:
        for mode in ("filter", "guarded"):
            reply = r[mode]["body"]["response"].strip()
            label = "support" if r["gold"] else "missing"
            if reply == "UNKNOWN" or (r["id"] == "transfer_5/missing" and "unknown" in reply):
                result = "refusal"
            elif r["id"] == "transfer_0/support":
                assert "UNKNOWN" in reply and "-4" in reply
                result = "contradictory_reply"
            elif r["id"] == "transfer_0/missing":
                assert "can reach" in reply
                result = "other_attribute"
            elif r["gold"]:
                assert r["gold"] in reply and "UNKNOWN" not in reply
                result = "supported_value"
            else:
                result = "asserts_unsupported_value"
            groups[mode+"/"+label][result] += 1
    return groups


def replay_policy(scorer, rows):
    counts = Counter()
    for r in rows:
        for mode in ("filter", "guarded"):
            body = r[mode]["body"]
            info = body["evidence"]
            if not info["candidates"]:
                assert info["decision"] == "bypass"
                continue
            ids, scores = zip(*info["candidates"])
            docs = [r["docs"][i] for i in ids]
            result, index = scorer.decide(1, r["question"], docs, scores, mode == "guarded")
            if (mode == "guarded" and result == "select" and len(r["docs"]) > len(docs)
                    and len(set(docs)) < len(docs)):
                result, index = "abstain", None
                counts["truncated_duplicates"] += 1
            assert result == info["decision"], (r.get("id"), mode, info)
            if index is not None:
                assert body["passage_ids"] == [ids[index]]
            counts[mode] += 1
    return counts


def encoder_inputs(root):
    """Reconstruct the original extractor inputs and the extra coverage run."""
    rows = [*cases(), *followup(), *holdout(), *contrasts()]
    expected = [(r["id"], r["question"], doc) for r in rows
                if r.get("group") != "route" or r["edit"] == "no_mark" for doc in r["docs"]]
    prior = read(root.parent, "reference-host.json")
    extra = [(f"legacy_{i}", r) for i, r in enumerate(prior) if r["filter"]["body"]["evidence"]["candidates"]]
    extra += [(r["id"], r) for r in cases() if r["edit"] in ("compound", "price_word", "address")]
    extra += [(r["id"], r) for r in [*final_check(), *measurements(), *transfer_check()]]
    supplement = [(key, r["question"], d) for key, r in extra for d in r["docs"]]
    assert len(expected) == 229 and len(supplement) == 301
    return {"platforms": expected, "supplement": supplement}


def cross_encoder(root, scorer, name, expected):
    """Use each platform's own extracted features, including the no-'?' control."""
    assert (root/f"{name}.tsv").read_bytes() == "".join(
        f"{q}\t{p}\n" for _, q, p in expected).encode()
    tables = []
    lookup = {}
    results = {}
    uploaded = read(root.parent, "policy-device.json")["hashes"]
    assert uploaded[name+".tsv"] == hashlib.sha256((root/f"{name}.tsv").read_bytes()).hexdigest()
    for target in ("host", "phone"):
        path = root/f"{name}-{target}.tsv"
        assert uploaded[path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
        lines = path.read_text().splitlines()
        assert lines[0] == "a39bcd6e1a98e506" and len(lines) == 1+len(expected)
        tables.append([list(map(float, line.split("\t"))) for line in lines[1:]])
        indexed = defaultdict(list)
        for (key, _, _), data in zip(expected, tables[-1]):
            assert all(map(math.isfinite, data))
            indexed[key].append(data)
        lookup[target] = indexed
        # Hold the encoder rows constant and switch the compiled library.
        # These runs include both score profiles and a guarded decision per row.
        calls = {}
        for platform in ("host", "phone"):
            output = (root/f"{name}-{target}-via-{platform}.tsv").read_text().splitlines()
            calls[platform] = [list(map(int, line.split("\t"))) for line in output]
            assert len(output) == len(expected) and all(len(row) == 4 for row in calls[platform])
        for (key, q, doc), data, result in zip(expected, tables[-1], calls["host"]):
            for profile in (1, 2):
                margin, code = result[2*(profile-1):2*profile]
                assert scorer.score(profile, data[1:]) == margin
                assert scorer.decide(profile, q, [doc], [margin], True)[0] == STATUS[code], (key, profile)
        results[target] = dict(rows=len(expected), differences=[
            [i, a, b] for i, (a, b) in enumerate(zip(calls["host"], calls["phone"])) if a != b])
    differences = Counter()
    details = []
    flips = []
    for i, ((key, q, d), a, b) in enumerate(zip(expected, *tables)):
        assert len(a) == len(b) == 19 and a[1:11] == b[1:11]
        assert scorer.lexical(q, d, a[1:]) == scorer.score(2, b[1:])
        m, n = [scorer.score(1, x[1:]) for x in (a, b)]
        differences["maxsim"] += a[0] != b[0]
        differences["features"] += a[1:] != b[1:]
        differences["margins"] += m != n
        if m != n:
            details.append([i, key, m, n, [j for j in range(18) if a[j+1] != b[j+1]]])
            for guarded in (False, True):
                left, right = [scorer.decide(1, q, [d], [margin], guarded)[0] for margin in (m, n)]
                if left != right:
                    flips.append([i, key, guarded, left, right])
    recorded = read(root, f"{name}.json")
    assert recorded["test_directory_removed"]
    assert recorded["hashes"][name+".tsv"] == hashlib.sha256((root/f"{name}.tsv").read_bytes()).hexdigest()
    if name == "platforms":
        assert differences == recorded["differences"] and details == recorded["margin_diffs"]
    return dict(rows=len(expected), differences=differences, margin_diffs=details, same_inputs=results,
                single_passage_decision_changes=flips), lookup


def check_ranking(scorer, rows, table, legacy=False):
    """Compare every scored passage ID, rank and integer margin to full encoder output."""
    checked = 0
    for row_index, row in enumerate(rows):
        key = f"legacy_{row_index}" if legacy else row["id"]
        hits = row["filter"]["body"]["evidence"]["candidates"]
        if key not in table:
            assert not hits and (legacy or row.get("group") == "route"), key
            continue
        full = table[key]
        assert len(full) == len(row["docs"])
        order = sorted(range(len(full)), key=lambda i: (-full[i][0], i))
        assert order[:5] == [i for i, m in hits], (key, order, hits)
        for i, margin in hits:
            assert scorer.score(1, full[i][1:]) == margin, (key, i, margin)
            checked += 1
    return checked


def raw_metrics(scorer, profile, rows, vectors, edited, extra, units):
    n = 18 if profile == 1 else 10
    grouped = defaultdict(Counter)
    singles = []
    stats = defaultdict(Counter)
    for r in rows:
        if r["group"] == "route":
            continue
        key = r["id"]
        scores = [scorer.score(profile, x) for x in vectors[key]]
        if len(scores) == 1:
            grouped[tuple(vectors[key][0][:n])][r["group"]] += 1
            singles.append((scores[0], r["group"]))
        for policy in ("raw", "guarded"):
            decision, chosen = scorer.decide(profile, r["question"], r["docs"], scores, policy == "guarded")
            stats[policy+"/"+r["group"]][decision] += 1
            if chosen is not None and chosen != r["source"] and r["source"] is not None:
                stats[policy+"/"+r["group"]]["wrong_source"] += 1
    # Select iff margin > cutoff. Any smaller cutoff accepts a negative.
    cutoff = max(v for v, label in singles if label == "missing")
    suffix = Counter()
    for r in edited:
        family, edit = r["id"].split("/")
        if edit != "control":
            suffix[edit] += extra[family+"/control"][0][:n] == extra[r["id"]][0][:n]
    unit_decisions = {}
    for r in contrasts():
        score = scorer.score(profile, units[r["id"]][0])
        unit_decisions[r["id"]] = [score] + [
            scorer.decide(profile, r["question"], r["docs"], [score], flag)[0] for flag in (False, True)]
    return dict(all_candidates=stats, single_passages=len(singles), distinct_vectors=len(grouped),
                identical_vector_minimum_errors=sum(min(g["supported"], g["missing"]) for g in grouped.values()),
                zero_false_select_cutoff=cutoff,
                supported_above_cutoff=sum(v > cutoff and label == "supported" for v, label in singles),
                unchanged_from_control=suffix, unit_probes_margin_raw_guarded=unit_decisions)


def historical(root, scorer):
    """Recheck both policies on the archived fit, including the cost of additional vetoes."""
    counts = defaultdict(Counter)
    original = read(root.parent, "cases.json")
    assert len(original) == 3732
    for r in original:
        x = r["features_with_score"][1:]
        assert scorer.lexical(r["question"], r["document"], x) == scorer.score(2, x)
        for profile in (1, 2):
            score = scorer.score(profile, x)
            field = "projection" if profile == 1 else "lexical_linear"
            assert score == math.floor(1000*r["margins"][field])
            args = profile, r["question"], [r["document"]], [score]
            a, b = (scorer.decide(*args, g)[0] for g in (False, True))
            assert a == b or (a == "select" and b == "abstain")
            label = "support" if r["supported"] else "missing"
            counts[f'{profile}/{r["split"]}'][f"{label}/{a}/{b}"] += 1
    assert counts == read(root, "archive-guard.json")
    return counts, original


def input_checks(root, scorer, original):
    """Replay malformed vectors, text errors and an independent threshold oracle."""
    misuse = read(root, "misuse.json")
    first = original[0]["features_with_score"][1:]
    for key, bad in misuse["updated"]["vectors"].items():
        x = (ct.c_double*18)(*first)
        old = misuse["released"]["vectors"][key]
        assert old["status"] == 1 and old["mods"] == bad["mods"]
        for i, v in bad["mods"].items():
            x[int(i)] = v
        output = INT(591)
        assert scorer.lib.mev_score(1, x, 18, ct.byref(output)) == bad["status"] == -1
        assert output.value == bad["output"] == 591
    assert len(misuse["updated"]["text"]) == len(misuse["released"]["text"]) == 4
    for old, bad in zip(misuse["released"]["text"], misuse["updated"]["text"]):
        assert old["code"] == 0 and bad["code"] == 1 and not bad["out"]
        assert (old["q"], old["p"]) == (bad["q"], bad["p"])
        x = (ct.c_double*10)()
        assert scorer.lib.mev_lexical(bytes.fromhex(bad["q"]), bytes.fromhex(bad["p"]), None, x) == -1
    rng, hist = random.Random(710357), Counter()
    for profile, low, high in ((1, -1726, 2069), (2, -1061, 1019)):
        for i in range(4096):
            margins = [rng.choice([low-1, low, low+1, high-1, high, high+1, 0, rng.randint(-7000, 7000)])
                       for _ in range(1+i%13)]
            m = max(margins)
            expected = ("abstain", None) if m < low else (
                ("defer", None) if m <= high else ("select", margins.index(m)))
            passages = ["The train ticket costs $12."] * len(margins)
            for guarded in (False, True):
                assert scorer.decide(profile, "How much is the train ticket?", passages, margins, guarded) == expected
            hist[f"{profile}/{expected[0]}"] += 1
    assert read(root, "policy-check.json") == dict(seed=710357, comparisons=sum(hist.values()), hist=hist)
    endings = read(root, "endings-host.json")
    assert endings == read(root, "endings-host-init.json") == read(root, "endings-host-san.json")
    assert [int(row.split("|")[-1]) for row in endings] == [4271]*5 + [-2147483648]
    repetitions = read(root, "fixed-query-rerun.json")
    assert len(repetitions) == 5
    assert all(values == [endings[i]]*4 for i, (_, values) in enumerate(repetitions))
    mobile = read(root.parent, "android-test.json")["endings"]
    assert [suffix for suffix, _ in mobile] == ["", "\n", "\r\n", "?", "?\n"]
    assert all(row.split("|")[-1] == "4271" for _, row in mobile)
    return dict(rejected_vectors=len(misuse["updated"]["vectors"]), rejected_texts=len(misuse["updated"]["text"]),
                threshold_trials=sum(hist.values()), query_endings=len(mobile), repeated_host_checks=20)


def legacy_trials(root, scorer, tables):
    summary, platforms = {}, []
    for target in ("host", "phone"):
        trials = read(root.parent, f"{target}.json")
        verify(trials)
        platforms.append(trials)
        data = {"replayed_decisions": replay_policy(scorer, trials),
                "checked_margins": check_ranking(scorer, trials, tables[target], legacy=True)}
        for name in (f"reference-{target}.json", f"before/{target}.json"):
            comparison = compare(read(root.parent, name), trials, MODES[:3])
            assert comparison == {"total": 300, "differences": []}
        data["prior_bodies_matched"] = comparison["total"]
        for label, rows in (("challenge", trials[:60]), ("transfer", trials[76:])):
            results = defaultdict(Counter)
            for r in rows:
                present = r["expected"] is not None
                expected = str(r["expected"]) if present else "UNKNOWN"
                for mode in MODES:
                    body = r[mode]["body"]
                    correct = body["response"].strip() == expected
                    item = results[mode]
                    item["total"] += 1
                    item["exact"] += correct
                    item["supported_exact" if present else "missing_exact"] += correct
                    if mode != "off":
                        item[body["evidence"]["decision"]] += 1
            data[label] = results
        summary[target] = data
    summary["cross_platform"] = compare(*platforms, MODES)
    return summary


def clients(root):
    """Compare command-line answers and diagnostics with the corresponding HTTP calls."""
    summary = {}
    for target in ("host", "phone"):
        rows = read(root.parent, target+".json")
        for group in ("responses", "followup", "pairs", "window"):
            rows.extend(read(root, f"{group}-{target}.json"))
        agents = read(root, "agents-host.json") if target == "host" else read(root.parent, "android-test.json")["agents"]
        expected = [(i, mode) for i in (0, 2, 9, 105, 112, 205, 207, 258, 259) for mode in MODES]
        assert [(a["i"], a["mode"]) for a in agents] == expected
        mismatches = []
        for a in agents:
            body = rows[a["i"]][a["mode"]]["body"]
            assert a["evidence"] == body.get("evidence")
            if a["output"] != body["response"].strip():
                mismatches.append([a["i"], a["mode"]])
        summary[target] = dict(diagnostics_matched=len(agents), answer_differences=mismatches)
    return summary


def check_indexes(root):
    """Link the recorded on-device file checks to each original text and repeated embedding."""
    rows = read(root.parent, "phone.json")
    for group in ("responses", "followup", "pairs", "window"):
        rows.extend(read(root, f"{group}-phone.json"))
    manifest = read(root, "indexed-passages.json")
    device = read(root.parent, "android-test.json")
    digest = hashlib.sha256("".join(f"{sha}  indices/{name}\n" for name, sha in manifest).encode()).hexdigest()
    assert device["hashes"]["index-digests.txt"] == digest
    assert len(manifest) == device["verified_chunk_files"] == len(dict(manifest))
    contents = dict(manifest)
    embeddings = {}
    for i, r in enumerate(rows):
        for j, text in enumerate(r["docs"]):
            path = f"{i}/chunk_{j}"
            assert contents[path+".txt"] == hashlib.sha256(text.encode()).hexdigest()
            emb = contents[path+".emb"]
            assert embeddings.setdefault(text, emb) == emb
    assert len(embeddings) == device["ingested"]
    assert sum(len(r["docs"]) for r in rows)*2 == len(manifest)
    return dict(indices=len(rows), distinct_texts=len(embeddings), verified_files=len(manifest))


def review_examples(scorer, by_text):
    """Build caller inputs from recorded host rows. Replay full and top-five results."""
    lines, expected = [], []
    metrics = defaultdict(Counter)
    subjects = [("first", (r for r in cases() if r["group"] != "route")),
                ("duplicates", window()), ("paraphrases", paraphrased_conflicts())]
    for group, trials in subjects:
        for row in trials:
            q, docs = row["question"], row["docs"]
            vectors = [by_text[q, d] for d in docs]
            ranked = sorted(range(len(docs)), key=lambda i: (-vectors[i][0], i))
            for profile, low in ((1, -1726), (2, -1061)):
                values = [scorer.score(profile, x[1:]) for x in vectors]
                for view, ids in (("all", ranked), ("top5", ranked[:5])):
                    texts = [docs[i] for i in ids]
                    scores = [values[i] for i in ids]
                    action, chosen = scorer.decide(profile, q, texts, scores, True)
                    if chosen is not None and (len(ids) != len(docs) or any(
                            m >= low and s != texts[chosen] for m, s in zip(scores, texts))):
                        action, chosen = "defer", None
                    if chosen is not None:
                        assert row["gold"] and ids[chosen] == row.get("source", 0)
                    label = "supported" if row["gold"] else "unsupported"
                    metrics[f"{group}/{profile}/{view}/{label}"][action] += 1
                    fields = [str(profile), str(len(docs)), str(len(ids)), q]
                    for score, text in zip(scores, texts):
                        fields.extend((str(score), text))
                    lines.append("\t".join(fields)+"\n")
                    expected.append([action, chosen])
    return "".join(lines).encode(), expected, metrics


def check_review(root, scorer, by_text):
    data, expected, metrics = review_examples(scorer, by_text)
    assert (root/"review.tsv").read_bytes() == data
    device = read(root.parent, "policy-device.json")
    assert device["hashes"]["review.tsv"] == hashlib.sha256(data).hexdigest()
    assert device["test_review"].startswith("PASS:")
    for target in ("host", "phone"):
        observed = []
        for line in (root/f"review-{target}.tsv").read_text().splitlines():
            code, selected = map(int, line.split("\t"))
            observed.append([STATUS[code], selected if selected != -1 else None])
        assert observed == expected
    return dict(per_platform=len(expected), actions=metrics)


def audit(root, scorer):
    main, edited, pairs = cases(), list(followup()), list(holdout())
    final, measures, transfer = list(final_check()), list(measurements()), list(transfer_check())
    limits, paraphrases = list(window()), list(paraphrased_conflicts())
    hashes = {}
    for name, group, expected in (
        ("followup", edited, "8bf981f4885a481bf74fde9b2072488665dccfa9f3e67603ed19b8cd955282ac"),
        ("units", list(contrasts()), "fa12a86656756ea87b50ebbff03bd3eae1a3820d21b0f22319bf06615e5608bd"),
        ("pairs", pairs, "8051e7cc38e271913c861f0b1cf2290e7fe84b77970fe87eae6f0c32112876ab"),
        ("final", final, "50072bce1432434fc989b9ba7bc99b0a49d27718e4cdde3b59550d9392463cb6"),
        ("measurements", measures, "409645730b824887ba2e96cd00947ab8ef7eb5fbf839d1dddbf0149765249602"),
        ("transfer", transfer, "35f6b569b3744b2c50f7a657d79501af64ed54c0f5814fbd3c8e39f09cc06cce"),
        ("window", limits, "fadae8ee197405a165de104b3481f97e788bde73185b5af4c792b06cde25c690"),
        ("paraphrases", paraphrases, "fb6637aa7af8c448a35f5088ae821af2c45115bd6a13b920e9278dab2526cf83")
    ):
        hashes[name] = hashlib.sha256(encoded(group)).hexdigest()
        assert hashes[name] == expected
    archive, original = historical(root, scorer)
    probes = [*main, *edited, *pairs, *final, *measures, *transfer]
    assert {r["question"] for r in original}.isdisjoint(r["question"] for r in [*probes, *contrasts()])
    assert {r["document"] for r in original}.isdisjoint(d for r in [*probes, *contrasts()] for d in r["docs"])
    vectors = features(root, "features", main)
    extra = features(root, "followup", edited)
    paired = features(root, "holdout", pairs)
    units = features(root, "units", list(contrasts()))
    cli = read(root, "lexical-host.json")
    assert cli == read(root, "lexical-phone.json")
    assert set(cli) == {"lexical", "guarded"}
    assert all(set(t) == {r["id"] for r in probes if len(r["docs"]) <= 5} for t in cli.values())
    encoder = {}
    tables = {"host": {}, "phone": {}}
    for name, inputs in encoder_inputs(root).items():
        encoder[name], lookup = cross_encoder(root, scorer, name, inputs)
        for target, block in lookup.items():
            assert tables[target].keys().isdisjoint(block)
            tables[target].update(block)
    later = [("final", final, features(root, "final", final)),
             ("measurements", measures, features(root, "measurements", measures)),
             ("transfer", transfer, features(root, "transfer", transfer))]
    for block in (vectors, extra, paired, units, *(data for _, _, data in later)):
        for key, values in block.items():
            assert [x[1:] for x in tables["host"][key]] == values, key
    # Both window experiments reuse the exact inputs from the first set.
    direct = {(r["question"], doc): x for r in main if r["group"] != "route"
              for doc, x in zip(r["docs"], vectors[r["id"]])}
    repeated = {r["id"]: [direct[r["question"], d] for d in r["docs"]] for r in limits+paraphrases}
    for target, indexed in tables.items():
        by_text = {(r["question"], d): x for r in main if r["group"] != "route"
                   for d, x in zip(r["docs"], indexed[r["id"]])}
        if target == "host":
            review = check_review(root, scorer, by_text)
        for r in limits+paraphrases:
            indexed[r["id"]] = [by_text[r["question"], d] for d in r["docs"]]
    result = dict(frozen_sha256=hashlib.sha256(encoded(main)).hexdigest(),
                  other_sha256=hashes, archive_guard=archive, legacy=legacy_trials(root, scorer, tables),
                  agents=clients(root), mobile_index=check_indexes(root), review_example=review,
                  paired_http=platform_summary(root),
                  memory=memory_summary(read(root, "memory-control.json")),
                  input_checks=input_checks(root, scorer, original),
                  cli_comparisons=sum(map(len, cli.values())), encoder=encoder)
    for r in probes:
        if len(r["docs"]) > 5:
            continue
        computed = [scorer.lexical(r["question"], d) for d in r["docs"]]
        for policy in ("lexical", "guarded"):
            received = cli[policy][r["id"]]
            assert received["profile"] == "lexical-v1"
            if not received["margins"]:
                assert r.get("group") == "route" and received["decision"] == "bypass" and received["selected"] is None
                assert all(m is None for m in computed)
                continue
            assert computed == received["margins"]
            decision = scorer.decide(2, r["question"], r["docs"], received["margins"], policy == "guarded")
            assert decision == (received["decision"], received["selected"])
    for profile, name in [(1, "aligned"), (2, "lexical")]:
        result[name] = raw_metrics(scorer, profile, main, vectors, edited, extra, units)
    for group, gold, data in [("responses", main, vectors), ("followup", edited, extra), ("pairs", pairs, paired),
                              *later, ("window", limits, repeated), ("paraphrases", paraphrases, repeated)]:
        platform = {}
        bodies = []
        both = group in ("responses", "followup", "pairs", "window")
        for target in (("host", "phone") if both else ("host",)):
            rows = read(root, f"{group}-{target}.json")
            assert [{k: v for k, v in r.items() if k not in MODES} for r in rows] == gold
            verify(rows)
            if group != "paraphrases":
                check_guard(rows)
            trials = summarize(rows)
            policy = replay_policy(scorer, rows)
            checked = check_ranking(scorer, rows, tables[target])
            platform[target] = dict(metrics=trials, replayed_decisions=policy, checked_margins=checked)
            if group == "responses":
                platform[target]["review"] = reviewed_answers(rows, target)
                earlier = read(root, f"before-{target}.json")
                platform[target]["before_vs_after"] = compare(earlier, rows, MODES[:3])
                platform[target]["source_first"] = sum(
                    r["source"] == r["off"]["body"]["passage_ids"][0] for r in rows if r["group"] == "supported")
                platform[target]["routing"] = {
                    r["edit"]: {m: r[m]["body"]["evidence"]["decision"] for m in MODES[1:]}
                    for r in rows if r["group"] == "route"}
            if group == "transfer":
                platform[target]["review"] = reviewed_transfer(rows)
            if group == "paraphrases":
                platform[target]["conflict_selections"] = [
                    r["id"] for r in rows[1::2] if r["guarded"]["body"]["evidence"]["decision"] == "select"]
                platform[target]["missing_competitor"] = [
                    r["id"] for r in rows[1::2] if len(r["docs"])-1 not in r["off"]["body"]["passage_ids"]]
                platform[target]["identical_bodies"] = {
                    m: [b["id"] for a, b in zip(rows[::2], rows[1::2]) if a[m]["body"] == b[m]["body"]]
                    for m in MODES}
            if group == "window":
                platform[target]["unseen_conflicts"] = [
                    r["id"] for r in rows[1::2] if 5 not in r["off"]["body"]["passage_ids"]]
                platform[target]["identical_to_control"] = {
                    m: sum(a[m]["body"] == b[m]["body"] for a, b in zip(rows[::2], rows[1::2]))
                    for m in MODES}
                if target == "host":
                    before = read(root, "before-window-host.json")
                    verify(before)
                    platform[target]["prior_metrics"] = summarize(before)
                    platform[target]["before_vs_after"] = compare(before, rows, MODES)
            if group in ("measurements", "final"):
                before = read(root, f"before-{group}-host.json")
                verify(before)
                assert not compare(before, rows, MODES[:3])["differences"]
                platform[target]["prior_metrics"] = summarize(before)
            bodies.append(rows)
        if len(bodies) == 2:
            platform["cross_platform"] = compare(*bodies, MODES)
        if group not in ("responses", "followup"):
            for p, name in ((1, "aligned"), (2, "lexical")):
                all_docs = defaultdict(Counter)
                for r in gold:
                    scores = [scorer.score(p, x) for x in data[r["id"]]]
                    for guard in (False, True):
                        decision, i = scorer.decide(p, r["question"], r["docs"], scores, guard)
                        label = "support" if r["gold"] else "missing"
                        all_docs[("guarded/" if guard else "raw/")+label][decision] += 1
                platform[name+"_all_candidates"] = all_docs
        result[group] = platform
    return result


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    suffix = "dylib" if sys.platform == "darwin" else "so"
    parser.add_argument("library", type=Path, help="path to libmoltar_evidence."+suffix)
    args = parser.parse_args()
    result = audit(args.records, Scorer(args.library))
    expected = args.records/"metrics.json"
    if expected.exists():
        assert result == json.loads(expected.read_bytes())
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
