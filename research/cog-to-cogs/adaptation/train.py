"""P1: matched, on-policy LoRA and random TinyLoRA pilot."""
import argparse
import gc
import math
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot
from pilot import tasks, torch


def grid():
    for seed in (41, 43, 47, 53, 59):
        yield f"lora-{seed}", seed, 2, 0, 0
        yield f"tiny-{seed}", seed, 4, 16, 1
    for rank, u, groups in ((2, 16, 1), (8, 16, 1), (4, 8, 1), (4, 32, 1), (4, 64, 1), (4, 8, 2)):
        yield f"tiny-r{rank}-u{u}-g{groups}-41", 41, rank, u, groups


def rollout(model, tok, prompts, rng):
    """Differentiate the log probabilities that actually produced each draw."""
    rows = [row for row in prompts for _ in range(4)]
    ids, mask = pilot.inputs(tok, rows)
    start = ids.size(1)
    active = torch.ones(len(rows), dtype=torch.bool)
    logp = torch.zeros(len(rows))
    for _ in range(4):
        distribution = pilot.logits(model, ids, mask).log_softmax(1)
        token = torch.multinomial(distribution.detach().exp(), 1, generator=rng)
        logp = logp + active * distribution.gather(1, token).squeeze(1)
        active = active & token[:, 0].ne(tasks.EOS)
        ids, mask = pilot.append(ids, mask, token[:, 0])
        if not active.any():
            break
    draws = [pilot.record(tok, row, seq) for row, seq in zip(rows, ids[:, start:].tolist())]
    reward = torch.tensor([x["grade"] == "correct" for x in draws], dtype=torch.float32).view(-1, 4)
    others = (reward.sum(1, keepdim=True) - reward) / 3
    loss = -(logp * (reward - others).flatten()).mean()
    return loss, draws, int(reward.sum()), int((reward != others).any(1).sum())


@torch.no_grad()
def delta_norm(layers):
    # Frobenius norm across all target weights, before rounding into BF16.
    return math.sqrt(sum(float(m.get_delta_weight("default").float().square().sum())
                         for m in layers.values()))


def train(path, out, tok, name, seed, rank, u, groups):
    begin = time.monotonic()
    base = pilot.load_model(path)
    frozen = pilot.frozen_signature(base)
    model, params, layers, config = pilot.inject(base, seed, rank, u, groups)
    if u:
        assert len(config["groups"]) == groups
        assert all(len(names) == 4 // groups for names in config["groups"].values())
    model.to(pilot.DEVICE).train()
    lr = 0.004 * math.sqrt(8 / u) if u else 0.001
    opt = torch.optim.Adam(params, lr=lr)
    order = tasks.load("train")
    random.Random(seed).shuffle(order)
    rng = torch.Generator().manual_seed(seed)
    assert delta_norm(layers) == 0
    start = time.monotonic()
    steps = []
    for i in range(0, len(order), 4):
        tick = time.monotonic()
        opt.zero_grad(set_to_none=True)
        loss, draws, hits, varying = rollout(model, tok, order[i:i + 4], rng)
        assert torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and p.grad.dtype == torch.float32 for p in params)
        norm = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
        opt.step()
        update = delta_norm(layers)
        assert math.isfinite(update)
        steps.append(dict(step=i // 4 + 1, draws=draws, hits=hits, varying=varying,
                          gradient_norm=float(norm), update_norm=update, seconds=time.monotonic() - tick))
    seconds = time.monotonic() - start
    assert len(steps) == 18 and steps[-1]["update_norm"] > 0
    results, times = pilot.evaluate(model, tok, tasks.load("dev"), ("greedy", "recommended"))
    model.cpu()
    assert frozen == pilot.frozen_signature(model)
    adapter = pilot.save_adapter(model, out / name)
    report = dict(name=name, config=config, adapter=adapter, lr=lr, frozen_base=True,
                  setup_seconds=start - begin, train_seconds=seconds, eval_seconds=times,
                  steps=steps, results=results, trainer=pilot.file_hash(Path(__file__)))
    # Publish one complete record only after checking the base and the saved adapter.
    tmp = out / f"{name}.partial"
    tmp.write_bytes(tasks.encoded(report) + b"\n")
    tmp.rename(out / f"{name}.json")
    print(name, "train reward", sum(s["hits"] for s in steps), "/288, dev",
          {m: sum(x["grade"] == "correct" for x in block) for m, block in results.items()},
          f"{seconds:.2f} training seconds", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    tok = pilot.check_baseline(args.checkpoint, args.out)
    smoke = pilot.read(args.out / "smoke.json")
    assert smoke["zero_identity"] and smoke["reload_exact"] and smoke["frozen_base"]
    assert smoke["gradient_norm"] > 0 and smoke["merged"] == smoke["unmerged"]
    assert smoke["logit_rms"] <= 0.15 and smoke["logit_max"] <= 1.25
    for arm in grid():
        done = args.out / f"{arm[0]}.json"
        if done.exists():
            record = pilot.read(done)
            assert record["trainer"] == pilot.file_hash(Path(__file__))
            assert record["name"] == arm[0] and len(record["steps"]) == 18
            continue
        train(args.checkpoint, args.out, tok, *arm)
        gc.collect()
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()
