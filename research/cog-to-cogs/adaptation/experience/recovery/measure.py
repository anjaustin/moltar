"""Live scorer, primary collection and independent same-shape score audit."""
from argparse import ArgumentParser
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panels as d
from panels import e, r
from liquid import Frozen, encode, prepare, signature, p, t


class Reader(Frozen):
    @t.inference_mode()
    def __call__(self, case):
        if case.body != case.sentence:
            return super().__call__(case)
        # A single-sentence request has identical full and focused prompts.
        # Keep the same two-candidate batch shape used for the exchanged reading.
        ids, positions = prepare(self.tok, case.prompts()[1])
        hidden = self.model.model(input_ids=t.tensor([ids], device=p.DEVICE),
                                  use_cache=False).last_hidden_state.cpu()[0]
        scores = self.focused(case)["scores"]
        return dict(key=e.digest(case.prompts()), state=signature(hidden, positions),
                    scores=[scores, scores])

    @t.inference_mode()
    def focused(self, case, audit=False):
        prompt = case.prompts()[1]
        options = case.options()[1]
        if audit:
            chat = "<|startoftext|><|im_start|>user\n"+prompt+"<|im_end|>\n<|im_start|>assistant\n"
            body = encode(self.tok, chat)
            labels = [encode(self.tok, clock+"<|im_end|>") for clock in options]
        else:
            body, _ = prepare(self.tok, prompt)
            labels = [encode(self.tok, clock)+[p.tasks.EOS] for clock in options]
        assert len(labels) == 2 and all(len(v) == 4 and v[-1] == 7 for v in labels)
        x = t.tensor([body+ids[:-1] for ids in labels], device=p.DEVICE)
        if audit:
            hidden = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden[:, len(body)-1:]).float().cpu()
            loss = t.nn.functional.cross_entropy(logits.flatten(0,1), t.tensor(labels).flatten(),
                                                 reduction="none")
            values = (-loss).reshape(2, 4)
        else:
            logits = self.model(input_ids=x, use_cache=False, logits_to_keep=4).logits.float().cpu()
            values = logits.log_softmax(-1).gather(2, t.tensor(labels)[:, :, None]).squeeze(-1)
        out = r.local(case, dict(zip(options, values.tolist())))
        r.margin(case, out)
        return out

    def calibrate(self, audit):
        result = {}
        for pattern in sorted(r.FORMS):
            pairs = []
            for spec in r.PROBES:
                case = r.synthetic(pattern, *spec)
                pairs.append([self.focused(c, audit) for c in (case, r.exchanged(case))])
            result[pattern] = pairs
        return result


def collect(checkpoint, dest, job):
    lock = d.locked()
    if dest.exists():
        raise FileExistsError(dest)
    audit = job == "audit"
    rows, _ = d.cases()
    data = []
    with Reader(checkpoint) as reader:
        start = perf_counter()
        if job != "signals":
            data.append(reader.calibrate(audit))
        if job != "probes":
            for i, row in enumerate(rows):
                if audit and row["block"] >= 2:
                    continue
                case = d.parse(row)
                # Exactly one case per call, as in the CLI. No cross-case batching or cache.
                raw = reader.audit(case) if audit else reader(case)
                e.observe(case, raw)
                alt = reader.focused(r.exchanged(case), audit)
                data.append(dict(index=i, original=raw, swapped=alt))
        seconds = perf_counter()-start
    header = dict(job=job, freeze=lock, base=e.BASE, seconds=seconds,
                  **{k:reader.meta[k] for k in ("system","python","revision","device")})
    with dest.open("x") as out:
        for obj in (header, *data):
            print(e.compact(obj), file=out)
    print(job, len(data), "records", round(seconds, 2), "s; all frozen parameters verified")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("job", choices=("signals", "probes", "audit"))
    args = parser.parse_args()
    collect(args.checkpoint, args.dest, args.job)
