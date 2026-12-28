"""Post-hoc numerical check of the one discrepant request. No grading or writes."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grade_memory as g
from liquid import Frozen, batches, encode, p, prepare, t


@t.inference_mode()
def compare(lfm):
    rows, _, primary, audit = g.load()
    idx = 939
    view = 1
    wanted = g.d.request(rows[idx])
    clocks = wanted.options()[view]
    body, _ = prepare(lfm.tok, wanted.prompts()[view])
    tasks = []
    for i, row in enumerate(rows):
        case = g.d.request(row)
        for j, (text, options) in enumerate(zip(case.prompts(), case.options())):
            prefix, _ = prepare(lfm.tok, text)
            if len(prefix) == len(body):
                tasks.extend((prefix+encode(lfm.tok, v), i, j, v) for v in options)
    part, = [b for b in batches(tasks) if any(t[1:3] == (idx, view) for t in b)]
    positions = [k for k, task in enumerate(part) if task[1:3] == (idx, view)]
    assert [part[k][3] for k in positions] == clocks
    original = t.tensor([task[0] for task in part], device=p.DEVICE)
    alone = original[positions]
    same = t.stack([alone[(i-positions[0])%2] for i in range(len(part))])
    labels = t.tensor([encode(lfm.tok, c)+[7] for c in clocks])
    references = [t.tensor([r[idx]["scores"][view][c] for c in clocks]) for r in (primary, audit)]
    result = dict(row=idx, positions=positions, original_size=len(part), comparisons={})
    states = []
    for kind, inputs, take in (("two", alone, [0,1]), ("original", original, positions),
                               ("copies", same, positions)):
        assert t.equal(inputs[take], alone)
        hidden = lfm.model.model(input_ids=inputs, use_cache=False).last_hidden_state
        logits = lfm.model.lm_head(hidden[:, -4:]).float().cpu()[take]
        states.append(hidden[take, -4:].float().cpu())
        scores = logits.log_softmax(-1).gather(2, labels.unsqueeze(-1)).squeeze(-1)
        ce = -t.nn.functional.cross_entropy(logits.flatten(0,1), labels.flatten(),
                                             reduction="none").reshape(2,4)
        result["comparisons"][kind] = dict(
            max_difference_from_primary=(scores-references[0]).abs().max().item(),
            max_difference_from_audit=(scores-references[1]).abs().max().item(),
            max_difference_between_loss_functions=(scores-ce).abs().max().item(),
            hidden_coordinates_different_from_two=(states[-1] != states[0]).sum().item())
    result["copies_match_original_states"] = t.equal(states[1], states[2])
    return result


if __name__ == "__main__":
    with Frozen(Path(sys.argv[1])) as model:
        report = compare(model)
    print(g.e.compact(report))
