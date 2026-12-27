"""Pinned P2 runtime. Independent policies share a frozen MPS forward pass."""
from pathlib import Path
import sys
from time import perf_counter

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import cases
import pilot as p
from pilot import torch as t


def save(path, record):
    assert not path.exists()
    tmp = path.with_suffix(".partial")
    tmp.write_text(cases.compact(record) + "\n")
    tmp.rename(path)


def setup(lab):
    lock = cases.locked()
    tok, meta = p.setup(lab / "lfm")
    meta.update(freeze=lock, runtime=p.file_hash(Path(__file__)))
    return tok, meta


def ids_for(tok, rows):
    answers = [tok.encode(r["answer"], add_special_tokens=False) for r in rows]
    assert all(len(x) == 1 for x in answers)
    return t.tensor(answers).flatten()


def batch(tok, rows, copies):
    ids, mask = p.inputs(tok, rows)
    return ids.repeat(copies, 1), mask.repeat(copies, 1)


def sample_draws(model, tok, rows, rngs):
    """Draw 4 continuations per prompt. Reuse the differentiated first position."""
    arms, size = len(rngs), len(rows)
    ids, mask = batch(tok, rows, arms)
    first = p.logits(model, ids, mask).log_softmax(1)
    a = t.cat([t.multinomial(block.exp(), 4, replacement=True, generator=rng)
               for block, rng in zip(first.detach().chunk(arms), rngs)])
    seq = a.flatten()
    ids, mask = p.append(ids.repeat_interleave(4, 0), mask.repeat_interleave(4, 0), seq)
    second = p.logits(model, ids, mask).log_softmax(1)
    b = t.cat([t.multinomial(block.exp(), 1, generator=rng)
               for block, rng in zip(second.detach().chunk(arms), rngs)])
    logp = first.gather(1, a).flatten() + seq.ne(p.tasks.EOS) * second.gather(1, b).flatten()
    replies = []
    for block in t.stack((seq, b.flatten()), 1).view(arms, size, 4, 2).tolist():
        replies.append([[p.record(tok, r, draw) for draw in draws] for r, draws in zip(rows, block)])
    reward = t.tensor([x["grade"] == "correct" for block in replies for draws in block
                       for x in draws], dtype=t.float32).view(arms, size, 4)
    adv = reward - (reward.sum(2, keepdim=True) - reward) / 3
    return (logp.view_as(adv) * adv).mean((1, 2)), replies


@t.no_grad()
def calibration(lab):
    tok, meta = setup(lab)
    model = p.load_model(lab / "lfm")
    meta.update(p.inventory(model))
    before = p.frozen_signature(model)
    model.to(p.DEVICE)
    screen = []
    start = perf_counter()
    for v in range(3):
        rows = cases.panel("calibration", dict.fromkeys(cases.FAMILIES, v))
        ids_for(tok, rows)
        rng = t.Generator().manual_seed(709)
        block = []
        for j in range(0, len(rows), 4):
            _, draws = sample_draws(model, tok, rows[j:j+4], [rng])
            block.extend(draws[0])
        screen.append(block)
        print(v, [sum(0 < sum(x["grade"] == "correct" for x in group) < 4
                      for group in block[k:k+16]) for k in (0, 16)], flush=True)
    elapsed = perf_counter() - start
    assert before == p.frozen_signature(model.cpu())
    selected = cases.choose(screen)
    save(lab / "records/calibration.jsonl", dict(meta=meta, screen=screen, selected=selected,
                                                 seconds=elapsed, base=cases.digest(before)))
    print("Calibration selection:", selected)


class Bank:
    """A batch member sees one set of 12 cores, independent of all other members.

    Each active weight gets U C Vt, with normalized SVD frames. C is either
    an independent zero probe per example or a linear function of 16 shared
    parameters per policy. All module outputs return to the original dtype.
    """
    def __init__(self, model):
        self.names = [n for n, kind, _ in p.inventory(model)["modules"]
                      if kind == "Linear" and n.endswith((".self_attn.v_proj", ".self_attn.out_proj"))]
        self.blocks = [int(n.split(".")[2]) for n in self.names[::2]]
        assert len(self.blocks) == 6 and len(self.names) == 12
        assert self.names == [f"model.layers.{b}.self_attn.{end}_proj"
                              for b in self.blocks for end in ("v", "out")]
        self.cores = self.activations = self.residuals = None
        self.frames, self.handles, self.fingerprints = [], [], []
        for j, name in enumerate(self.names):
            layer = model.get_submodule(name)
            u, s, vt = t.linalg.svd(layer.weight.float(), full_matrices=False)
            assert s[3] > 0
            u, vt = u[:, :4].contiguous(), vt[:4].clone()
            assert t.allclose(u.T @ u, t.eye(4), atol=2e-5)
            assert t.allclose(vt @ vt.T, t.eye(4), atol=2e-5)
            self.frames.append((u.to(p.DEVICE), vt.to(p.DEVICE)))
            self.fingerprints.append(p.tasks.digest(u.numpy().tobytes() + vt.numpy().tobytes()))
            self.handles.append(layer.register_forward_hook(self.hook(j)))
        for layer in model.model.layers:
            self.handles.append(layer.register_forward_hook(self.residual))
        assert all(not x.requires_grad for x in model.parameters())
        self.model = model.to(p.DEVICE)

    def hook(self, j):
        u, vt = self.frames[j]

        def apply(module, inputs, out):
            if self.cores is None:
                return out
            count, length, _ = out.shape
            x = t.nn.functional.linear(inputs[0].float(), vt)
            if self.activations is not None:
                y = out[:, -1].float() @ u
                self.activations[j] = (y[:, :, None] * x[:, -1, None, :]).detach()
            c = self.cores[:, j]
            assert count % len(c) == 0
            edit = t.bmm(x.reshape(len(c), -1, 4), c.transpose(1, 2))
            delta = t.nn.functional.linear(edit.reshape(count, length, 4), u)
            return (out + delta).to(out.dtype)

        return apply

    def residual(self, module, inputs, out):
        if self.residuals is not None:
            hidden = out if isinstance(out, t.Tensor) else out[0]
            self.residuals.append(hidden[:, -1].detach().float())

    def set(self, cores):
        assert cores.shape[1:] == (12, 4, 4) and cores.dtype == t.float32
        self.cores = cores.to(p.DEVICE)

    def finish(self, frozen):
        self.cores = None
        for h in self.handles:
            h.remove()
        assert cases.digest(p.frozen_signature(self.model.cpu())) == frozen


@t.no_grad()
def evaluate(model, tok, rows, arms, modes=cases.MODES):
    """Reset sampling per batch and position to prevent cross-policy RNG drift."""
    results = [{key: [] for key in modes} for _ in range(arms)]
    for start in range(0, len(rows), 8):
        part = rows[start:start+8]
        initial, masks = batch(tok, part, arms)
        first = p.logits(model, initial, masks)
        for mode, seed in modes.items():
            ids, mask = initial, masks
            ended = t.zeros(len(ids), dtype=t.bool)
            for step in range(8):
                scores = p.logits(model, ids, mask) if step else first
                if seed is None:
                    token = scores.argmax(1)
                else:
                    stream = seed + 1000 * start + step
                    token = t.cat([p.sample(s, x, "recommended", t.Generator().manual_seed(stream))
                                   for s, x in zip(scores.chunk(arms), ids.chunk(arms))])
                ids, mask = p.append(ids, mask, token)
                ended |= token.eq(p.tasks.EOS)
                if ended.all():
                    break
            for records, block in zip(results, ids[:, initial.shape[1]:].chunk(arms)):
                records[mode].extend(p.record(tok, row, seq) for row, seq in zip(part, block.tolist()))
    return results


if __name__ == "__main__":
    calibration(Path(sys.argv[1]))
