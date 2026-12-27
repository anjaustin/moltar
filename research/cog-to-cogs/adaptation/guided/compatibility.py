"""Compare the batched implementation with a saved, reloaded PEFT TinyLoRA."""
import gc
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from runtime import batch, cases, ids_for, p, save, t
from trial import open_run, set_vectors, load_file, vector_hash


def probe(model, tok, rows, vector):
    ids, mask = batch(tok, rows, 4)
    target = ids_for(tok, rows).repeat(4)[:, None]
    first = p.logits(model, ids, mask)
    extended, mask = p.append(ids, mask, target.flatten())
    second = p.logits(model, extended, mask)
    logp = first.log_softmax(1).gather(1, target).flatten() + second.log_softmax(1)[:, p.tasks.EOS]
    gradient = t.autograd.grad(logp.mean(), vector)[0]
    return t.stack((first, second)).detach(), gradient.detach().cpu().flatten()


def check(lab):
    tok, screen, bank, maps = open_run(lab)
    folder = lab / "records"
    profile = p.read(folder / "profile.jsonl")
    seed = cases.SEEDS[0]
    fit = folder / f"fit-{seed}-0.jsonl"
    record = p.read(fit)
    v = load_file(lab / f"v-{seed}-0.safetensors")["v"]
    assert vector_hash(v) == record["vectors"]
    examples = cases.panel("calibration", screen["selected"])
    rows = examples[:4] + examples[16:20]
    # Hold the batch shape constant. Replicate one policy in all four positions.
    names = [f"{arm}.{seed}" for arm in ("A3", "A6")]
    reference = {}
    for name in names:
        vec = v[record["names"].index(name)].clone().requires_grad_()
        set_vectors(bank, maps[name].repeat(4, 1, 1), vec.repeat(4, 1))
        reference[name] = probe(bank.model, tok, rows, vec)
    frames = {n: (u.cpu(), vt.cpu()) for n, (u, vt) in zip(bank.names, bank.frames)}
    bank.finish(screen["base"])
    del bank
    gc.collect()
    t.mps.empty_cache()

    results = {}
    for name in names:
        q = maps[name]
        index = [i for i in range(12) if q[16*i:16*i+16].any()]
        targets = [profile["modules"][i] for i in index]
        assert len(targets) == 4
        base = p.load_model(lab / "lfm")
        config = p.peft.TinyLoraConfig(task_type="CAUSAL_LM", target_modules=targets,
                                       u=16, r=4, weight_tying=.75, projection_seed=seed,
                                       save_projection=True)
        wrapped = p.peft.get_peft_model(base, config)
        config.base_model_name_or_path, config.revision = p.MODEL, p.REV
        vector = wrapped.base_model.tinylora_v["default"]["0"]
        assert sum(x.numel() for x in wrapped.parameters() if x.requires_grad) == 16
        with t.no_grad():
            vector.copy_(v[record["names"].index(name)])
            for i, target in zip(index, targets):
                u, vt = frames[target]
                layer = base.get_submodule(target)
                assert layer.tinylora_v["default"][layer._tinylora_v_key["default"]] is vector
                # Use the exact experiment frames instead of PEFT's rounded SVD factors.
                layer.tinylora_A["default"].copy_(vt)
                layer.tinylora_B["default"].copy_(u)
                layer.tinylora_P["default"].copy_(q[16*i:16*i+16].T.reshape(16, 4, 4))
                expected = u @ (q[16*i:16*i+16] @ vector).reshape(4, 4) @ vt
                t.testing.assert_close(layer.get_delta_weight("default"), expected, rtol=1e-5, atol=1e-8)
        with TemporaryDirectory(dir=lab) as path:
            storage = p.save_adapter(wrapped, Path(path))
            assert cases.digest(p.frozen_signature(base)) == screen["base"]
            del layer, base, wrapped, vector
            gc.collect()
            restored = p.peft.PeftModel.from_pretrained(
                p.load_model(lab / "lfm"), path, local_files_only=True, is_trainable=True
            ).to(p.DEVICE).eval()
            vector = restored.base_model.tinylora_v["default"]["0"]
            logits, gradient = probe(restored, tok, rows, vector)
        expected, grad = reference[name]
        drift = (logits - expected).abs()
        greedy = (logits.argmax(-1) == expected.argmax(-1))
        cosine = float(t.nn.functional.cosine_similarity(gradient, grad, dim=0))
        assert greedy.all() and float(drift.max()) <= 0.25 and cosine > .99
        assert cases.digest(p.frozen_signature(restored.cpu())) == screen["base"]
        results[name] = dict(storage=storage, max_logits=float(drift.max()),
                             rms_logits=float(drift.square().mean().sqrt()),
                             greedy_exact=bool(greedy.all()), cosine=cosine,
                             max_gradient=float((gradient-grad).abs().max()))
        print(name, results[name], flush=True)
        del restored, vector
        gc.collect()
        t.mps.empty_cache()
    save(folder / "compatibility.jsonl", dict(source=p.file_hash(Path(__file__)), fit=p.file_hash(fit),
         rows=[r["i"] for r in rows], results=results))


if __name__ == "__main__":
    check(Path(sys.argv[1]))
