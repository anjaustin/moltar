"""Fill every gap preceding a measured crossing; never assume monotonic learning."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefix import ORDERS, batch, check_batch, digest, labels, load, save, score


def missing(records):
    jobs = []
    for order in ORDERS:
        points = {int(i): data for i, data in records[order].items()}
        normal = min(i for i, v in points.items() if v["normal"]["exact"] > 874)
        reset = min(i for i, v in points.items() if v.get("reset", {}).get("new_pair"))
        for k in range(max(normal, reset)):
            need_reset = k < reset and "reset" not in points.get(k, {})
            if need_reset or k not in points:
                jobs.append((order, k, need_reset))
    return jobs


def start(b, path):
    global rows, root
    rows, root = labels(b), path


def read(job):
    order, k, reset = job
    d = root/f"{order}-{k}"
    item = dict(normal=score(d/"normal.bin", rows))
    if reset:
        item["reset"] = score(d/"reset.bin", rows)
    return order, k, item


def cover(b, prior, run, original, dest):
    check_batch(b, prior, run, original)
    first = load(original/"scores.json")
    assert first["sealed"] == digest(original/"sealed.json")
    jobs = missing(first["scores"])
    batch(b, prior, run, dest, jobs)
    assert check_batch(b, prior, run, dest)["jobs"] == list(map(list, jobs))
    result = {}
    with ProcessPoolExecutor(5, initializer=start, initargs=(b, dest/"records")) as pool:
        for order, k, data in pool.map(read, jobs, chunksize=4):
            old = first["scores"][order].get(str(k))
            if old:
                assert data["normal"] == old["normal"]
                key = f"records/{order}-{k}/normal.bin"
                assert digest(dest/key) == digest(original/key)
            result.setdefault(order, {})[k] = data
    check_batch(b, prior, run, dest)
    save(dest/"scores.json", dict(parent=digest(original/"scores.json"), sealed=digest(dest/"sealed.json"),
                                  source=digest(Path(__file__)), scores=result))
    for order in ORDERS:
        keys = {**first["scores"][order], **{str(k): v for k, v in result[order].items()}}
        print(order, "first above constant", min(int(k) for k, v in keys.items() if v["normal"]["exact"] > 874),
              "first pair, new pair", [min(int(k) for k, v in keys.items()
              if v.get("reset", {}).get(key)) for key in ("pair", "new_pair")])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 6:
        sys.exit("python -IB cover.py BUILD_ROOT PRIOR RUN INITIAL_BATCH NEW_BATCH")
    cover(*map(Path, sys.argv[1:]))
