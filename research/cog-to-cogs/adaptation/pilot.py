"""P0: offline LFM2.5 baseline and a disposable TinyLoRA round trip."""
import argparse
import gc
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import peft
import torch
import transformers

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks


HERE = tasks.HERE
MODEL = "LiquidAI/LFM2.5-350M"
REV = "9921cd4d82c0e3986887aa4b376f9446729ef8a3"
DEVICE = "mps"
MODES = {"greedy": None, "recommended": 0.1, "warm": 0.7}


def write(path, data):
    with path.open("x") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(path.read_bytes())


def file_hash(path):
    import hashlib
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_model(path):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False, dtype=torch.bfloat16,
        attn_implementation="eager", use_safetensors=True)
    assert model.config.model_type == "lfm2" and model.config.eos_token_id == tasks.EOS
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    return model.eval().requires_grad_(False)


def inventory(model):
    layers = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Linear, torch.nn.Conv1d)):
            layers.append([name, type(module).__name__, list(module.weight.shape)])
    blocks = [n for n, layer in model.named_modules() if type(layer).__name__ == "Lfm2Attention"]
    targets = [name for name, kind, _ in layers if kind == "Linear" and
               name.rpartition(".")[0] in blocks[-2:] and
               name.rpartition(".")[2] in ("v_proj", "out_proj")]
    assert len(blocks) == 6 and len(targets) == 4
    assert sum(k == "Conv1d" for _, k, _ in layers) == 10
    return dict(parameters=sum(p.numel() for p in model.parameters()), dtype="bfloat16",
                architecture=type(model).__name__, modules=layers, targets=targets)


def setup(path):
    if not __debug__ or sys.version_info[:2] != (3, 12) or not torch.backends.mps.is_available():
        raise SystemExit("Run on an MPS host with Python 3.12 and assertions enabled")
    torch.set_num_threads(4)
    versions = {}
    for line in (HERE / "requirements.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            versions[name] = importlib.metadata.version(name)
            assert versions[name] == version, name
    files = {}
    for line in (HERE / "checkpoint.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        files[name] = file_hash(path / name)
        assert files[name] == expected, name
    assert {f.name for f in path.iterdir()} == set(files), "Use an isolated checkpoint directory"
    sources = {s: file_hash(HERE / s) for s in ("tasks.py", "task_manifest.json", "PROTOCOL.md",
                                                "pilot.py", "checkpoint.sha256", "requirements.txt")}
    info = dict(model=MODEL, revision=REV, files=files, device=DEVICE, system=platform.platform(),
                python=platform.python_version(), packages=versions, sources=sources,
                torch_commit=torch.version.git_version,
                peft_revision="0ea6d9656692aacf3f2e996cb156bcdfeaa63963",
                transformers_revision="7c10499824af65dad91c0f7e0122ab6282d5994c")
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True,
                                                          trust_remote_code=False)
    assert tokenizer.eos_token_id == tasks.EOS and tokenizer.pad_token_id == 0
    tokenizer.padding_side = "left"
    return tokenizer, info


def inputs(tok, rows):
    dialogs = [[dict(role="user", content=row["prompt"])] for row in rows]
    batch = tok.apply_chat_template(dialogs, add_generation_prompt=True, tokenize=True,
                                    return_tensors="pt", padding=True, pad_to_multiple_of=8)
    ids, mask = batch["input_ids"], batch["attention_mask"]
    assert mask[:, -1].all() and (ids.ne(0) == mask.bool()).all()
    return ids, mask


def logits(model, ids, mask):
    out = model(input_ids=ids.to(DEVICE), attention_mask=mask.to(DEVICE),
                use_cache=False, logits_to_keep=1).logits[:, -1]
    out = out.float().cpu()
    assert torch.isfinite(out).all()
    return out


def append(ids, mask, sampled):
    return torch.cat((ids, sampled[:, None]), 1), torch.cat((mask, torch.ones_like(mask[:, :1])), 1)


def record(tok, row, ids):
    ended = tasks.EOS in ids
    if ended:
        ids = ids[:ids.index(tasks.EOS) + 1]
    content = ids[:-1] if ended else ids
    text = tok.decode(content, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    return dict(i=row["i"], ids=ids, text=text, grade=tasks.score(row, text, ended),
                repeated=tasks.repeated(content))


def sample(scores, ids, mode, generator):
    if mode == "greedy":
        return scores.argmax(1)
    # Same penalty, temperature and top-k cutoff (including ties) as the
    # model card. Sampling on CPU keeps the random stream independent of MPS.
    seen = torch.zeros_like(scores, dtype=torch.bool).scatter_(1, ids, True)
    seen[:, 0] = False
    adjusted = torch.where(scores < 0, scores * 1.05, scores / 1.05)
    scores = torch.where(seen, adjusted, scores) / MODES[mode]
    cutoff = scores.topk(50, dim=1).values[:, -1:]
    probs = scores.masked_fill(scores < cutoff, -torch.inf).softmax(1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(1)


@torch.no_grad()
def evaluate(model, tok, rows, modes):
    model.eval()
    output, times = {}, {}
    for mode in modes:
        start = time.monotonic()
        rng = torch.Generator().manual_seed(1729)
        results = []
        for j in range(0, len(rows), 8):
            batch = rows[j:j + 8]
            ids, mask = inputs(tok, batch)
            width = ids.size(1)
            for _ in range(8):
                next_id = sample(logits(model, ids, mask), ids, mode, rng)
                ids, mask = append(ids, mask, next_id)
                if ids[:, width:].eq(tasks.EOS).any(1).all():
                    break
            results.extend(record(tok, row, seq) for row, seq in zip(batch, ids[:, width:].tolist()))
        times[mode] = time.monotonic() - start
        output[mode] = results
    return output, times


def baseline(path, out):
    tok, meta = setup(path)
    rows = tasks.load("dev")
    runs, timings = [], []
    for _ in range(2):
        base = load_model(path)
        meta.update(inventory(base))
        result, secs = evaluate(base.to(DEVICE), tok, rows, MODES)
        result["cap"] = [record(tok, row, r["ids"][:2]) for row, r in zip(rows, result["greedy"])]
        runs.append(result)
        timings.append(secs)
        del base
        gc.collect()
        torch.mps.empty_cache()
    assert runs[0] == runs[1]
    write(out / "model_manifest.json", meta)
    write(out / "baseline.json", dict(runs=runs, seconds=timings))
    print("Identical baseline loads:", {m: sum(x["grade"] == "correct" for x in block)
                                        for m, block in runs[0].items()})


def inject(base, seed, rank, u, groups):
    targets = inventory(base)["targets"]
    torch.manual_seed(seed)
    if u:
        cfg = peft.TinyLoraConfig(task_type="CAUSAL_LM", target_modules=targets, u=u, r=rank,
                                  weight_tying=1 - groups / len(targets), projection_seed=seed,
                                  save_projection=True)
    else:
        cfg = peft.LoraConfig(task_type="CAUSAL_LM", target_modules=targets, r=rank, lora_alpha=rank)
    wrapped = peft.get_peft_model(base, cfg)
    cfg.base_model_name_or_path, cfg.revision = MODEL, REV
    params = [p for p in wrapped.parameters() if p.requires_grad]
    assert params and all(p.dtype == torch.float32 for p in params)
    permitted = ".tinylora_v." if u else ".lora_"
    assert all(permitted in n for n, p in wrapped.named_parameters() if p.requires_grad)
    layers = {name: base.get_submodule(name) for name in targets}
    config = dict(seed=seed, rank=rank, u=u, targets=targets, coefficients=sum(p.numel() for p in params),
                  coefficient_bytes=sum(p.element_size() * p.numel() for p in params))
    if u:
        vectors = wrapped.base_model.tinylora_v["default"]
        assert len(vectors) == groups and config["coefficients"] == u * groups
        assignment, dimensions = {}, {}
        for name, layer in layers.items():
            key = layer._tinylora_v_key["default"]
            assert layer.tinylora_v["default"][key] is vectors[key]
            assignment.setdefault(key, []).append(name)
        for k, names in assignment.items():
            matrices = [layers[n].tinylora_P["default"].flatten(1) for n in names]
            dimensions[k] = int(torch.linalg.matrix_rank(torch.cat(matrices, 1).double()))
        config.update(groups=assignment, map_ranks=dimensions, weight_tying=cfg.weight_tying)
    return wrapped, params, layers, config


def save_adapter(model, folder):
    model.save_pretrained(folder, safe_serialization=True, save_embedding_layers=False)
    files = {k.name: k.stat().st_size for k in folder.iterdir() if k.is_file()}
    assert {"adapter_config.json", "adapter_model.safetensors"} <= files.keys()
    return dict(files=files, total_bytes=sum(files.values()),
                weights_sha256=file_hash(folder / "adapter_model.safetensors"))


def frozen_signature(model):
    return [tasks.digest(p.detach().cpu().view(torch.uint8).numpy().tobytes())
            for p in model.parameters() if p.dtype == torch.bfloat16]


def check_baseline(path, out):
    tok, meta = setup(path)
    meta.update(inventory(load_model(path)))
    assert meta == read(out / "model_manifest.json")
    previous = read(out / "baseline.json")["runs"]
    assert len(previous) == 2 and previous[0] == previous[1]
    return tok


def smoke(path, out):
    tok = check_baseline(path, out)
    train = tasks.load("train")
    probes = [train[i] for i in (0, 1, 36, 37)]
    ids, mask = inputs(tok, probes)
    base = load_model(path)
    before = frozen_signature(base)
    original = logits(base.to(DEVICE), ids, mask)
    model, params, layers, cfg = inject(base.cpu(), 41, 4, 16, 1)
    model.to(DEVICE).eval()
    first = logits(model, ids, mask)
    assert torch.equal(first, original)
    target = [tok.encode(row["answer"], add_special_tokens=False) for row in probes]
    assert all(len(x) == 1 for x in target)
    opt = torch.optim.Adam(params, lr=0.004 * (8 / 16) ** 0.5)
    loss = torch.nn.functional.cross_entropy(first, torch.tensor(target).flatten())
    loss.backward()
    grad = float(torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True))
    assert grad > 0
    opt.step()
    with torch.no_grad():
        trained = logits(model, ids, mask)
    assert not torch.equal(first, trained)
    unmerged, _ = evaluate(model, tok, probes, ["greedy"])
    model.cpu()
    assert before == frozen_signature(model)
    storage = save_adapter(model, out / "smoke-adapter")
    restored = peft.PeftModel.from_pretrained(load_model(path), out / "smoke-adapter",
                                             local_files_only=True).to(DEVICE).eval()
    with torch.no_grad():
        assert torch.equal(logits(restored, ids, mask), trained)
    assert evaluate(restored, tok, probes, ["greedy"])[0] == unmerged
    merged = restored.cpu().merge_and_unload(safe_merge=True)
    assert all(p.dtype == torch.bfloat16 for p in merged.parameters())
    changes = {}
    for name, layer in layers.items():
        delta = layer.get_delta_weight("default").detach()
        w = layer.base_layer.weight
        new = merged.get_submodule(name).weight
        assert torch.equal((w.float() + delta).bfloat16(), new)
        changes[name] = dict(changed=int((new != w).sum()), delta_norm=float(delta.norm()))
    assert sum(x["changed"] for x in changes.values()) > 0
    folder = out / "merged"
    merged.save_pretrained(folder)
    copy = load_model(folder).to(DEVICE)
    final = logits(copy, ids, mask)
    drift = (final - trained).abs()
    rms, peak = float(drift.square().mean().sqrt()), float(drift.max())
    greedy, _ = evaluate(copy, tok, probes, ["greedy"])
    report = dict(config=cfg, adapter=storage, gradient_norm=grad, changes=changes,
                  logit_rms=rms, logit_max=peak, unmerged=unmerged, merged=greedy,
                  merged_bytes=sum(f.stat().st_size for f in folder.iterdir()),
                  merged_weights_sha256=file_hash(folder / "model.safetensors"),
                  zero_identity=True, frozen_base=True, reload_exact=True)
    print("Smoke: RMS, max, greedy parity", rms, peak, greedy == unmerged)
    assert rms <= 0.15 and peak <= 1.25 and greedy == unmerged
    write(out / "smoke.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["baseline", "smoke"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.stage == "baseline":
        args.out.mkdir(parents=True)
        baseline(args.checkpoint, args.out)
    else:
        smoke(args.checkpoint, args.out)
