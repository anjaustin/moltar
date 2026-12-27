"""Verify the recorded P0/P1 experiment with only the Python standard library."""
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tasks


SEEDS = (41, 43, 47, 53, 59)
MODES = {"greedy", "recommended"}
RECORDS = tasks.HERE / "records"


def validate(row, sample, pieces, limit):
    ids = sample["ids"]
    assert row["i"] == sample["i"] and 0 < len(ids) <= limit
    assert tasks.EOS not in ids[:-1]
    ended = ids[-1] == tasks.EOS
    assert ended or len(ids) == limit
    content = ids[:-1] if ended else ids
    text = "".join(pieces[str(i)] for i in content)
    assert text == sample["text"]
    assert sample["grade"] == tasks.score(row, text, ended)
    assert sample["repeated"] == tasks.repeated(content)
    return sample["grade"] == "correct"


def plans():
    for seed in SEEDS:
        yield f"lora-{seed}", (seed, 2, 0, 0)
        yield f"tiny-{seed}", (seed, 4, 16, 1)
    for r, u, g in ((2, 16, 1), (8, 16, 1), (4, 8, 1), (4, 32, 1), (4, 64, 1), (4, 8, 2)):
        yield f"tiny-r{r}-u{u}-g{g}-41", (41, r, u, g)


def training(meta, configs, steps):
    assert set(configs) == set(steps) == set(dict(plans()))
    rows = tasks.load("train")
    for name, (seed, r, u, groups) in plans():
        arm = configs[name]
        cfg = arm["config"]
        assert arm["name"] == name and arm["frozen_base"] and arm["reload_exact"]
        assert (cfg["seed"], cfg["rank"], cfg["u"]) == (seed, r, u)
        targets = meta["targets"]
        assert cfg["targets"] == targets
        if u:
            assert cfg["coefficients"] == groups * u
            assert cfg["groups"] == {str(k): targets[k*4//groups:(k+1)*4//groups] for k in range(groups)}
            assert cfg["weight_tying"] == 1 - groups / 4
            assert set(cfg["map_ranks"]) == set(cfg["groups"])
            assert all(0 < rank <= min(u, r*r*4//groups) for rank in cfg["map_ranks"].values())
        else:
            assert cfg["coefficients"] == r * sum(sum(shape) for n, _, shape in meta["modules"]
                                                   if n in targets)
        assert cfg["coefficient_bytes"] == 4 * cfg["coefficients"]
        assert arm["lr"] == (0.004 * math.sqrt(8 / u) if u else 0.001)
        assert arm["adapter"]["total_bytes"] == sum(arm["adapter"]["files"].values())
        order = list(range(72))
        random.Random(seed).shuffle(order)
        logs = steps[name]
        assert len(logs) == 18 and logs[-1]["update_norm"] > 0
        assert 0 < sum(s["seconds"] for s in logs) <= arm["train_seconds"]
        for j, step in enumerate(logs):
            assert step["step"] == j + 1 and step["seconds"] > 0
            assert all(math.isfinite(step[key]) and step[key] >= 0
                       for key in ("update_norm", "gradient_norm"))
            assert len(step["draws"]) == 16
            hits = Counter()
            for k, draw in enumerate(step["draws"]):
                i = order[4*j + k//4]
                hits[i] += validate(rows[i], draw, meta["pieces"], 4)
            assert sum(hits.values()) == step["hits"]
            assert sum(0 < n < 4 for n in hits.values()) == step["varying"]
            if not step["varying"]:
                assert step["gradient_norm"] == 0


def load(folder=RECORDS):
    if not __debug__:
        raise SystemExit("Enable assertions for the recount")
    sealed = set()
    for line in (folder / "records.sha256").read_text().splitlines():
        expected, name = line.split("  ")
        assert Path(name).name == name and name not in sealed
        assert tasks.digest((folder / name).read_bytes()) == expected, name
        sealed.add(name)
    assert sealed == {"adapter_config.json", "model_manifest.json", "merged_model_manifest.json",
                      "eval_results.csv", "training_log.jsonl"}
    meta = json.loads((folder / "model_manifest.json").read_bytes())
    assert set(meta["sources"]) == {"tasks.py", "pilot.py", "train.py", "PROTOCOL.md",
                                    "task_manifest.json", "checkpoint.sha256", "requirements.txt"}
    for name, h in meta["sources"].items():
        assert tasks.digest((tasks.HERE / name).read_bytes()) == h, name
    assert meta["files"] == {name: h for h, name in (
        line.split("  ") for line in (tasks.HERE / "checkpoint.sha256").read_text().splitlines())}
    assert meta["parameters"] == 354483968 and meta["dtype"] == "bfloat16"
    assert meta["targets"] == [f"model.layers.{i}.self_attn.{p}_proj"
                               for i in (12, 14) for p in ("v", "out")]
    assert meta["pieces"][str(tasks.EOS)] == "<|im_end|>"
    smoke = json.loads((folder / "merged_model_manifest.json").read_bytes())
    assert smoke["frozen_base"] and smoke["zero_identity"] and smoke["reload_exact"]
    assert 0 < smoke["gradient_norm"] < math.inf
    assert 0 <= smoke["logit_rms"] <= 0.15 and 0 <= smoke["logit_max"] <= 1.25
    assert smoke["merged"] == smoke["unmerged"] and len(smoke["merged"]["greedy"]) == 4
    assert sum(v["changed"] for v in smoke["changes"].values()) > 0
    train = tasks.load("train")
    for i, x in zip((0, 1, 36, 37), smoke["merged"]["greedy"]):
        validate(train[i], x, meta["pieces"], 8)
    configs = json.loads((folder / "adapter_config.json").read_bytes())
    steps = defaultdict(list)
    for line in (folder / "training_log.jsonl").read_bytes().splitlines():
        s = json.loads(line)
        steps[s["name"]].append(s)
    training(meta, configs, steps)
    cases = tasks.load("dev")
    outputs = defaultdict(lambda: defaultdict(list))
    with (folder / "eval_results.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            block = outputs[row.pop("arm")][row.pop("mode")]
            row["i"] = int(row["i"])
            row["ids"] = list(map(int, row["ids"].split()))
            assert row["repeated"] in ("0", "1")
            row["repeated"] = bool(int(row["repeated"]))
            block.append(row)
    assert set(outputs) == {"frozen-1", "frozen-2"} | set(configs)
    repeat = outputs.pop("frozen-2")
    assert outputs["frozen-1"] == repeat
    for name, modes in outputs.items():
        assert set(modes) == (MODES | {"warm", "cap"} if name == "frozen-1" else MODES)
        for mode, block in modes.items():
            assert len(block) == len(cases) == 48
            for case, sample in zip(cases, block):
                validate(case, sample, meta["pieces"], 2 if mode == "cap" else 8)
                if mode == "cap":
                    assert sample["ids"] == modes["greedy"][case["i"]]["ids"][:2]
    return cases, outputs, configs, steps


def metrics(cases, results):
    stats = Counter(x["grade"] for x in results)
    stats["repeat"] = sum(x["repeated"] for x in results)
    stats["complete"] = len(cases) - stats["limit"]
    for i in range(0, len(cases), 2):
        case, (a, b) = cases[i], results[i:i+2]
        hits = int(a["grade"] == "correct") + int(b["grade"] == "correct")
        stats[case["family"]] += hits
        stats[case["family"] + "_pairs"] += hits == 2
        stats["pairs"] += hits == 2
        stats["changed" if case["change"] else "unchanged"] += hits == 2
        stats["same_on_change"] += case["change"] and a["text"] == b["text"]
    return stats


def comparison(cases, outputs, arm, mode):
    """Percentage-point change, preserving seed and evidence-pair dependence."""
    def hits(block):
        return [sum(x["grade"] == "correct" for x in block[i:i+2]) for i in range(0, 48, 2)]

    base = hits(outputs["frozen-1"][mode])
    differences = [[x - b for x, b in zip(hits(outputs[f"{arm}-{seed}"][mode]), base)]
                   for seed in SEEDS]
    strata = defaultdict(list)
    for j, row in enumerate(cases[::2]):
        strata[row["family"], row["change"]].append(j)
    rng = random.Random(913)
    samples = []
    for _ in range(10000):
        seeds = rng.choices(differences, k=5)
        pairs = [j for group in strata.values() for j in rng.choices(group, k=len(group))]
        samples.append(median(sum(d[j] for j in pairs) for d in seeds))
    samples.sort()
    return tuple(round(x * 100 / 48, 3) for x in
                 (median(map(sum, differences)), samples[249], samples[9749]))


def main():
    cases, outputs, configs, steps = load(Path(sys.argv[1]) if len(sys.argv) > 1 else RECORDS)
    print("Validated 16 runs, 288 updates, 4608 training samples and 1920 evaluation records.")
    print("arm decoder correct complete invalid repeat balance update pairs changed unchanged same-on-change")
    for name, modes in outputs.items():
        for mode, block in modes.items():
            m = metrics(cases, block)
            print(name, mode, *(m[k] for k in ("correct", "complete", "invalid", "repeat", "balance",
                                               "update", "pairs", "changed", "unchanged", "same_on_change")))
    print("Median change and paired 95% interval in percentage points:")
    for arm in ("tiny", "lora"):
        for mode in ("recommended", "greedy"):
            print(arm, mode, comparison(cases, outputs, arm, mode))
    print("arm coefficients bytes training-hits varying-prompt-groups update-norm train-seconds")
    for name, _ in plans():
        cfg, log = configs[name], steps[name]
        print(name, cfg["config"]["coefficients"], cfg["adapter"]["total_bytes"],
              sum(s["hits"] for s in log), sum(s["varying"] for s in log),
              round(log[-1]["update_norm"], 6), round(cfg["train_seconds"], 2))


if __name__ == "__main__":
    main()
