"""BF16 MPS adapter. Import only for local inference, never for offline replay."""
from itertools import groupby
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import engine as e
import pilot as p
from pilot import torch as t


def encode(tok, text):
    return tok.encode(text, add_special_tokens=False)


def prepare(tok, text):
    chat = tok.apply_chat_template([dict(role="user", content=text)],
                                   tokenize=False, add_generation_prompt=True)
    enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
    ends = {end:i for i, (_, end) in enumerate(enc["offset_mapping"])}
    # Last non-space token before each time. No value from the answer suffix.
    positions = [ends[len(chat[:m.start()].rstrip())] for m in e.CLOCK.finditer(chat)]
    return enc["input_ids"], positions


def signature(hidden, positions):
    a, b = positions
    delta = hidden[b].float() - hidden[a].float()
    return f"{e.ternary(delta.tolist()):0512x}"


def batches(tasks):
    for _, group in groupby(sorted(tasks, key=lambda x:len(x[0])), key=lambda x:len(x[0])):
        items = list(group)
        for i in range(0, len(items), 32):
            yield items[i:i+32]


class Frozen:
    def __init__(self, checkpoint):
        self.tok, self.meta = p.setup(Path(checkpoint))
        self.model = p.load_model(Path(checkpoint))
        self.before = p.frozen_signature(self.model)
        if e.digest(self.before) != e.BASE:
            raise ValueError("unexpected parameter hashes")
        self.model.to(p.DEVICE)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if p.frozen_signature(self.model.cpu()) != self.before:
            raise RuntimeError("model changed")

    def __call__(self, case):
        return self.measure([case])[0]

    @t.inference_mode()
    def measure(self, cases):
        rows, prefixes, candidates = [], [], []
        for case in cases:
            row = dict(key=e.digest(case.prompts()), scores=[{}, {}])
            rows.append(row)
            for j, (prompt, options) in enumerate(zip(case.prompts(), case.options())):
                body, positions = prepare(self.tok, prompt)
                if j == 1:
                    prefixes.append((body, positions, row))
                for clock in options:
                    label = encode(self.tok, clock) + [p.tasks.EOS]
                    assert len(label) == 4 and self.tok.decode(label[:-1]) == clock
                    candidates.append((body + label[:-1], label, clock, row["scores"][j]))
        # This call has no continuation tokens at all. No padding in either path.
        for part in batches(prefixes):
            x = t.tensor([item[0] for item in part], device=p.DEVICE)
            hidden = self.model.model(input_ids=x, use_cache=False).last_hidden_state.cpu()
            for h, (_, positions, row) in zip(hidden, part):
                row["state"] = signature(h, positions)
        for part in batches(candidates):
            x = t.tensor([item[0] for item in part], device=p.DEVICE)
            target = t.tensor([item[1] for item in part])
            logits = self.model(input_ids=x, use_cache=False, logits_to_keep=4).logits.float().cpu()
            lp = logits.log_softmax(-1).gather(2, target[:, :, None]).squeeze(-1)
            assert t.isfinite(lp).all()
            for seq, (_, _, clock, table) in zip(lp.tolist(), part):
                table[clock] = seq
        return rows

    @t.inference_mode()
    def audit(self, case):
        """One request, literal prefix, explicit head and cross entropy for every clock."""
        row = dict(key=e.digest(case.prompts()), scores=[])
        for j, (prompt, options) in enumerate(zip(case.prompts(), case.options())):
            chat = ("<|startoftext|><|im_start|>user\n" + prompt +
                    "<|im_end|>\n<|im_start|>assistant\n")
            body = encode(self.tok, chat)
            pos = [len(encode(self.tok, chat[:m.start()].rstrip()))-1
                   for m in e.CLOCK.finditer(chat)]
            assert (body, pos) == prepare(self.tok, prompt)
            labels = [encode(self.tok, v+"<|im_end|>") for v in options]
            x = t.tensor([body+ids[:-1] for ids in labels], device=p.DEVICE)
            hidden = self.model.model(input_ids=x, use_cache=False).last_hidden_state
            logits = self.model.lm_head(hidden[:, len(body)-1:]).float().cpu()
            loss = t.nn.functional.cross_entropy(logits.flatten(0, 1), t.tensor(labels).flatten(),
                                                 reduction="none")
            row["scores"].append(dict(zip(options, (-loss).reshape(-1, 4).tolist())))
            if j == 1:
                states = [signature(h, pos) for h in hidden.cpu()]
                assert len(set(states)) == 1
                row["state"] = states[0]
        return row
