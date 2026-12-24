"""Score the recordings, including interventions made inside repeated states.

    python -IB report.py DATASET TAPE DOCUMENT_RUN_ROOT RECORDINGS NEW_RESULTS
"""
from collections import Counter, defaultdict
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from records import (ABSENT, DOC, PAIRS, boundaries, digest, load, recordings, save,
                     scoring, topic, traces, verify)


def score(batch, boundary, body, words, bigrams):
    status, totals, survival = Counter(), Counter(), Counter()
    items = []
    for r, (row, history, _, target) in zip(batch, boundary, strict=True):
        q = [x for x, _ in history[1:]]
        status[r.status] += 1
        y = r.units
        totals["emitted"] += len(y)
        totals["longest"] = max(totals["longest"], len(y))
        totals["correct_first"] += bool(y) and y[0] == target[0]
        exact = r.status == "end" and y == target
        totals["exact"] += exact
        totals["exact_body"] += exact and row in body
        totals["end_with_letters"] += r.status == "end" and any(topic.is_word(x, words) for x in y)
        for k in range(1, min(5, len(target))+1):
            survival[k] += y[:k] == target[:k]
        for a, b in zip((q[-1],)+y, y):
            totals["unseen_transitions"] += (a, b) not in bigrams
        items.append(topic.summarise(q, y, words))
    return dict(status=status, **totals, exact_through=[survival[k] for k in range(1, 6)],
                topic=topic.totals([x for x in items if x])), items


def compare(batch, mixed, local, boundary):
    c = Counter()
    for r, m, l, (_, _, _, target) in zip(batch, mixed, local, boundary, strict=True):
        c["mixed_cycle_to_end"] += m.status == "cycle" and r.status == "end"
        c["new_cycles_vs_mixed"] += m.status != "cycle" and r.status == "cycle"
        c["both_cycle"] += r.status == m.status == "cycle"
        c["same_response_as_mixed"] += r == m
        c["same_response_as_local"] += r == l
        c["missing_status_changed"] += (r.status == "missing") != (l.status == "missing")
        c["changed_first_vs_local"] += r.first() != l.first()
        scoring.compare(c, -1 if r.first() == ABSENT else r.first(),
                        -1 if l.first() == ABSENT else l.first(), -1 if target[0] == ABSENT else target[0])
    assert c["changed_first_vs_local"] == c.pop("changed")
    return c


def outcome(r, original):
    if r.status != "cycle":
        return r.status
    if original.status == "cycle" and r.loop() == original.loop():
        return "same_period"
    return "different_period"


def edge(x, step, words):
    def text(i):
        return "<missing>" if i == ABSENT else "<END>" if i == 0 else words[i]

    return dict(input=text(x), path=text(step.local), final=text(step.answer),
                replacements=[dict(rank=k+1, cue=text(u), before=text(a), after=text(b),
                                   visits=n, support_before=left, support_after=right,
                                   score_class=cls, retain=keep, replace=take)
                              for k, u, a, b, n, left, right, cls, keep, take in step.wins])


def diagnose(folder, boundary, responses, items, branches, words):
    total, first, stop, periods, per_prompt = (Counter() for _ in range(5))
    groups = defaultdict(Counter)
    pulse, first_cut = defaultdict(Counter), defaultdict(Counter)
    by_period = defaultdict(lambda: defaultdict(Counter))
    short_exits = Counter()
    sample = None
    mixed = responses["mixed"]
    for i, (m, l, trace, (row, h, _, _)) in enumerate(zip(
            mixed, responses["local"], traces(folder, mixed), boundary, strict=True)):
        q = tuple(x for x, _ in h[1:])
        text = q+m.units
        group = groups[m.status]
        group["prompts"] += 1
        group["emitted"] += len(m.units)
        group["control_emitted"] += len(l.units)
        group["shorter_than_local"] += len(m.units) < len(l.units)
        x, y = items["mixed"][i], items["local"][i]
        if x and y:
            group["topic_common"] += 1
            group["distinct_delta"] += x["distinct"]-y["distinct"]
            group["reused_delta"] += x["reused"]-y["reused"]

        def origin(j):
            if not j:
                return "handoff"
            cue = trace[j].wins[-1][1]
            return "generated" if cue in m.units[:j-1] else "observed"

        changed = [j for j, d in enumerate(trace) if d.answer != d.local]
        for j in changed:
            d = trace[j]
            total[origin(j)] += 1
            total["direct_to_END"] += d.answer == 0
            total["direct_from_END"] += d.local == 0
        if changed:
            j = changed[0]
            assert m.units[:j] == l.units[:j]
            local = l.units[j] if j < len(l.units) else ABSENT if l.status == "missing" else 0
            assert trace[j].local == local
            first[m.status+"_"+origin(j)] += 1
            branch = branches[i, j, 1]
            assert branch.first() == trace[j].local
            first_cut[m.status][outcome(branch, m)] += 1
            if sample is None:
                sample = dict(row=row, unit=j+1, origin=origin(j),
                              prompt=" ".join(words[a] if a != ABSENT else "<?>" for a in q),
                              change=edge(text[len(q)+j-1], trace[j], words),
                              before=" ".join(words[a] for a in m.units[:j]),
                              original_next=[words[a] for a in m.units[j:j+3]],
                              split_next=[words[a] for a in responses["split"][i].units[j:j+3]],
                              pulse_next=[words[a] for a in branch.units[:3]])
            if m.status == "end" and len(m.units) < len(l.units):
                k = changed[-1]
                d = trace[k]
                stop["shorter_natural"] += 1
                stop["final_change_to_newline"] += words[d.answer] == "\n"
                stop["final_change_to_period"] += words[d.answer] == "."
                stop["immediate_END_after_newline_override"] += (
                    k+1 == len(m.units) and words[d.answer] == "\n")
                short_exits[text[len(q)+k-1], d] += 1
        else:
            assert m == l

        if m.status == "cycle":
            period = m.loop()
            periods[period] += 1
            active = [j for j in changed if j >= m.entry]
            per_prompt[len(active)] += 1
            permanent = branches.pop((i, m.entry, 0))
            assert permanent.first() == trace[m.entry].local
            pulse["disconnect_at_entry"][outcome(permanent, m)] += 1
            for j in active:
                r = branches[i, j, 1]
                assert r.first() == trace[j].local
                result = outcome(r, m)
                pulse["one_local_step"][result] += 1
                by_period[period][origin(j), text[len(q)+j-1], trace[j]][result] += 1
            pulse["cue_origin"].update(origin(j) for j in active)
        for j in changed:
            if j == changed[0] or (m.status == "cycle" and j >= m.entry):
                branches.pop((i, j, 1))
    assert not branches
    cycles = [dict(period=[words[u] for u in lp], prompts=n, changes=[
        dict(origin=src, **edge(x, d, words), suppress_once=results)
        for (src, x, d), results in by_period[lp].items()]) for lp, n in periods.most_common()]
    return dict(changes=total, first_change=first, suppress_first_change=first_cut,
                by_original_status=groups, shortened=stop, first_example=sample,
                frequent_last_changes=[dict(count=n, **edge(x, d, words))
                                       for (x, d), n in short_exits.most_common(3)],
                changes_per_period=per_prompt, interventions=pulse, cycles=cycles)


def report(dataset, tape, base, out, result):
    receipt = verify(tape, base, out)
    replay = load(out/"replay.json")
    assert replay["recordings"] == digest(out/"recordings.json")
    assert replay["reader"] == digest(HERE/"replay.py") and replay["common"] == digest(HERE/"records.py")
    assert replay["path_reader"] == digest(DOC/"replay.py")
    old = load(DOC/"results.json")
    words = load(tape/"vocab.json")
    with TemporaryDirectory(dir=out) as tmp:
        rows, prompts, _, _ = scoring.prepare(dataset, tape, Path(tmp), b" ")
        for name in ("forced.bin", "free.bin"):
            assert digest(Path(tmp)/name) == digest(base/"eval"/name)
    body = {i for i, (q, _) in prompts.items() if not q.lstrip().startswith(b"=")}
    bigrams = {(a, b) for row in topic.rows(tape/"train.bin") for a, b in zip(row, row[1:])}
    arms, original_status = {}, {}
    for arm, control in PAIRS.items():
        folder = out/arm
        boundary = boundaries(base, folder)
        assert [i for i, *_ in boundary] == list(prompts)
        responses, branches = recordings(folder, len(prompts))
        original_status[arm] = [r.status for r in responses["mixed"]]
        modes, items = {}, {}
        for mode, batch in responses.items():
            col = int(mode not in ("local", "late"))
            assert all(r.first() == b[2][col] for r, b in zip(batch, boundary, strict=True))
            scores, items[mode] = score(batch, boundary, body, words, bigrams)
            if mode in ("local", "mixed"):
                name = arm if mode == "mixed" else control
                prev = old["free_generation"][name]
                assert all(scores[k] == prev[k] for k in scores.keys() & prev.keys())
                assert scores["topic"] == old["topic_measure"][name]
            scores["paired"] = compare(batch, responses["mixed"], responses["local"], boundary)
            modes[mode] = scores
        audit = diagnose(folder, boundary, responses, items, branches, words)
        paired = {f"{a} minus {b}": topic.paired(items, a, b)
                  for a, b in (("mixed", "local"), ("split", "local"), ("split", "mixed"))}
        assert paired["mixed minus local"] == old["topic_comparisons"][f"{arm} minus {control}"]
        missing = [b for b, r in zip(boundary, responses["split"], strict=True) if r.status == "missing"]
        arms[arm] = dict(control=control, observed=old["validation_nonblank"][arm],
                         missing_after_unknown=sum(h[-1][0] == ABSENT for _, h, _, _ in missing),
                         missing_with_unknown_target=sum(y[0] == ABSENT for _, _, _, y in missing),
                         matched_observed=receipt["matched"][arm], modes=modes, paired_topic=paired,
                         audit=audit, replay=replay["arms"][arm])
        print(arm, {m: dict(v["status"]) for m, v in modes.items()})
        print("Trapped states:", dict(audit["interventions"]), "Shortened:", audit["shortened"])
    joint = Counter("/".join(status) for status in zip(*original_status.values(), strict=True))
    save(result, dict(inputs=receipt["inputs"], build=receipt["build"], reader=digest(Path(__file__)),
                      recordings=digest(out/"recordings.json"), replay=digest(out/"replay.json"),
                      validation_rows=len(rows), prompts=len(prompts), body=len(body),
                      original_status_order=list(original_status), original_status_joint=joint,
                      real_topic=old["topic_measure"]["true continuation"], arms=arms))
    print("Saved", result, digest(result))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 6:
        sys.exit("python -IB report.py DATASET TAPE DOCUMENT_RUN_ROOT RECORDINGS NEW_RESULTS")
    report(*map(Path, sys.argv[1:]))
