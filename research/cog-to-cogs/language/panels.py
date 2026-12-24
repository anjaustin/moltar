"""Fixed experiments. Each Fit constructs a new speaker and its arithmetic audit."""
from collections import Counter, defaultdict
from itertools import product

from grade import ARMS, MODES, Fit, add_pair, common
import trials as env


def gap(ledger):
    results, boundaries, work = defaultdict(Counter), defaultdict(Counter), {}
    for k, invert, mode in product(range(16), range(2), MODES):
        pair = list(env.gap(invert))
        lessons = [(stem+b" sometimes "+verb, 0) for _, stem, verb in pair]
        fit = Fit(ledger, ["gap", k, invert], lessons, mode, table=env.code(k),
                  literal=not k and not invert and mode == "learn")
        boundaries[mode].update(fit.learning)
        for arm, n in product(ARMS, ("color", 1, 2, 8, 64, 1024, "exchange")):
            counts = results[f"{mode}/{arm}/{n}"]
            hits = []
            for i, (color, stem, verb) in enumerate(pair):
                donor = None
                if n == "color":
                    prompt = color
                    expected = lessons[i][0]
                elif n == "exchange":
                    prompt = stem+b" sometimes"
                    donor = pair[1-i][1]+b" sometimes"
                    expected = prompt+b" "+pair[1-i][2]
                else:
                    prompt = stem+b" sometimes"*n
                    expected = prompt+b" "+verb
                hits.append(fit.free([n, i], arm, prompt, expected, counts, exchange=donor)[0])
            add_pair(counts, hits)
        costs = fit.finish()
        if not k and not invert:
            work[mode] = costs
    return dict(scores=results, training_boundaries=boundaries, first_fit=work)


def agreement(ledger):
    scores, variants = defaultdict(Counter), defaultdict(Counter)
    work, examples = {}, {}
    for invert, backwards, mode in product(range(2), range(2), MODES):
        lessons = env.agreement(invert)
        if backwards:
            lessons.reverse()
        name = ["agreement", invert, backwards]
        fit = Fit(ledger, name, [(s, 0) for s in lessons], mode,
                  literal=not invert and not backwards and mode == "learn")
        for index, (kind, reps, probes) in enumerate(env.agreement_probes(invert)):
            assert all(expected not in lessons and flipped not in lessons for _, expected, flipped in probes)
            same = len({fit.model.start(fit.encode(p)) for p, _, _ in probes}) == 1
            for arm in ARMS:
                counts = scores[f"{mode}/{arm}/{kind}/{reps}"]
                hits, opposite = [], []
                for j, (prompt, expected, flipped) in enumerate(probes):
                    out = fit.free([kind, reps, index, j], arm, prompt, expected, counts)
                    ok, full, status, steps, _ = out
                    hits.append(ok)
                    opposite.append(status == "end" and full == fit.encode(flipped))
                    if mode == "learn" and not invert and not backwards and reps == 1:
                        examples.setdefault(f"{kind}/{arm}/{j}", dict(
                            prompt=prompt.decode(), required=expected.decode(), actual=full.decode(),
                            status=status, route=[s for _, s, _ in steps]))
                counts["identical_states"] += same
                counts["hidden_reversal"] += sum(opposite)
                counts["reversed_pairs"] += all(opposite)
                add_pair(counts, hits)
                if mode == "learn":
                    detail = variants[f"{invert}/{backwards}/{arm}/{kind}"]
                    detail.update(correct=sum(hits), cases=2, pairs=1, both=int(all(hits)))
        costs = fit.finish()
        if not invert and not backwards:
            work[mode] = costs
    return dict(scores=scores, examples=examples, learned_by_convention_order=variants, first_fit=work)


def room(ledger):
    cases, work, examples = {}, {}, {}
    kinds = ("primary", "lamp", "opaque", "twice", "silent", "reversed", "cut",
             "backwards", "remap", "surprise")
    setups = [(order, kind, "learn") for order in env.ORDERS for kind in kinds]
    setups += [("separated", "primary", m) for m in MODES if m != "learn"]
    for order, kind, mode in setups:
        lessons, ports, listener = env.room(order, kind)
        fit = Fit(ledger, ["room", order, kind], lessons, mode, ports,
                  literal=(order, kind, mode) == ("separated", "primary", "learn"))
        inverse = {goal:text for text, goal in listener.items()}
        arms = ARMS if (order, kind) == ("separated", "primary") else ("transfer",)
        for arm, training in product(arms, (True, False)):
            split = "replay" if training else "new"
            key = f"{order}/{kind}/{mode}/{arm}/{split}"
            counts = cases[key] = Counter()
            outcomes, exact = [], []
            for goal in env.goals(training):
                i, j, b = goal
                expected = inverse[goal]
                assert (expected in {s for s, _ in lessons}) == training
                signal = 0 if kind == "cut" else env.encode(kind, goal)
                ok, full, status, steps, _ = fit.free([split, goal], arm, b"", expected, counts, signal)
                # For joined text a legal command still requires the listener's real spaces.
                command = full if status == "end" else None
                before = 0 if b else env.ALL
                after = env.execute(listener, before, command)
                target = 1 << (10*i+j)
                changed = before ^ after
                success = changed == target
                collateral = changed & ~target
                assert success == (command == expected)
                assert after & ~env.ALL == 0
                reads = [port for _, _, q in steps for port, _ in q]
                counts.update(legal=int(command in listener), objective=int(success),
                              requested_changed=int(bool(changed & target)),
                              collateral=int(bool(collateral)), untouched=int(not changed),
                              literal=int(command == expected), all_ports=ports)
                counts["max_reads"] = max(counts["max_reads"], len(reads))
                outcomes.append(success)
                exact.append(ok)
                ledger.record("effect", key, goal, before, after, target, success)
                if not training and len(outcomes) <= 2:
                    examples.setdefault(key, []).append(dict(
                        goal=goal, output=full.decode(), required=expected.decode(),
                        status=status, reads=reads, success=success,
                        effect=env.change(before, after) if changed else None))
                if b:
                    add_pair(counts, outcomes[-2:])
                    counts["text_pairs"] += all(exact[-2:])
            assert counts["cases"] == 100 and counts["pairs"] == 50
            assert counts["objective"] + counts["collateral"] + counts["untouched"] == 100
        cost = fit.finish()
        if kind == "primary" or order == "separated":
            work[f"{order}/{kind}/{mode}"] = cost
    return dict(scores=cases, examples=examples, work=work)


def english(ledger, free_sink):
    scores, work, boundaries = {}, {}, {}
    for fold, lessons, held in env.prose():
        for mode in MODES:
            fit = Fit(ledger, ["english", fold], [(s, 0) for s in lessons], mode)
            boundaries[f"{fold}/{mode}"] = fit.boundaries(held.values())
            for arm in ARMS:
                free, forced = Counter(), Counter()
                scores[f"{fold}/{mode}/{arm}"] = dict(free=free, forced=forced)
                for key, text in held.items():
                    prompt = b" ".join(text.split()[:8])
                    assert text not in lessons and text.startswith(prompt+b" ")
                    fit.forced(key, arm, text, forced)
                    ok, full, status, steps, start = fit.free(key, arm, prompt, text, free)
                    prefix = fit.encode(prompt)
                    assert full.startswith(prefix)
                    actual, target = full[len(prefix):], fit.encode(text)[len(prefix):]
                    shared = common(actual, target)
                    free.update(shared_bytes=shared, generated_bytes=len(actual),
                                target_bytes=len(target), any_emission=int(bool(actual)))
                    free_sink.append(dict(fold=fold, file=key[0], paragraph=key[1], mode=mode,
                                          arm=arm, prompt=prefix.decode(), status=status,
                                          cycle_start=start, steps=len(steps), correct=ok,
                                          continuation=actual.decode(errors="backslashreplace"),
                                          shared_bytes=shared))
                assert forced["transitions"] == (forced["hits"]+forced["wrong"]+
                                                 forced["missing"]+forced["conflict"])
            work[f"{fold}/{mode}"] = fit.finish()
    grouped = {}
    for k, item in scores.items():
        fold, mode, arm = k.split("/")
        if fold != "within":
            dest = grouped.setdefault(f"{mode}/{arm}", dict(forced=Counter(), free=Counter()))
            for kind in dest:
                dest[kind].update(item[kind])
    return dict(scores=scores, disjoint_file_tests=grouped, boundaries=boundaries, work=work)
