"""Read exact Hugging Face WikiText-2 raw records. No stripping or filtering."""
from hashlib import sha256
from pathlib import Path
import sys
from urllib.request import urlopen


REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET = "Salesforce/wikitext"
CONFIG = "wikitext-2-raw-v1"
FILES = {
    "train": (36718, "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7"),
    "validation": (3760, "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c"),
    "test": (4358, "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"),
}


def records(directory, split):
    import pyarrow.parquet as pq
    count, digest = FILES[split]
    path = Path(directory)/(split+"-00000-of-00001.parquet")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}/{CONFIG}/{path.name}"
        with urlopen(url, timeout=120) as response:
            raw = response.read()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Unexpected download: {path}")
        with path.open("xb") as out:
            out.write(raw)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Unexpected corpus: {path}")
    table = pq.read_table(path)
    if table.column_names != ["text"] or len(table) != count:
        raise ValueError(f"Unexpected schema or row count: {path}")
    return [s.encode("utf-8") for s in table["text"].to_pylist()]


if __name__ == "__main__":
    for split in FILES:
        rows = records(sys.argv[1], split)
        print(split, len(rows), sum(map(len, rows)), FILES[split][1])
