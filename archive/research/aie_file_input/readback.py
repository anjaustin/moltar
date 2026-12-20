"""Inspect a captured Devonn frame or extract one raw numeric plane. Offline only."""

import argparse
import gzip
import json
from pathlib import Path

from devonn import LAYOUT, SLICES, digest, unpack


def load(path):
    opener = gzip.open if path.suffix == ".gz" else open
    # Even 3 * 1024 anchors fit in a 128 KiB header. Bound decompression.
    with opener(path, "rb") as fp:
        return unpack(fp.read(sum(SLICES.values()) + 131073))


def channel(planes, name, index):
    width, height, count, order = LAYOUT[name]
    if not 0 <= index < count:
        raise ValueError(f"{name} has channels 0..{count-1}")
    if order == "HWC":
        return planes[name][index::count]
    size = width * height
    return planes[name][index*size:(index+1)*size]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="host dump (.bin) or gzip archive (.gz)")
    parser.add_argument("--plane", choices=LAYOUT)
    parser.add_argument("--channel", type=int, help="one zero-based channel, emitted as row-major bytes")
    parser.add_argument("--output", type=Path, help="new file for the selected data")
    args = parser.parse_args()
    if (args.output or args.channel is not None) and not args.plane:
        parser.error("--output and --channel require --plane")
    try:
        job, planes = load(args.capture)
        details = {}
        for name in ([args.plane] if args.plane else LAYOUT):
            w, h, count, order = LAYOUT[name]
            data = planes[name]
            if args.channel is not None:
                data = channel(planes, name, args.channel)
                count, order = 1, "HW"
            details[name] = {
                "width": w, "height": h, "channels": count, "order": order, "selected": args.channel,
                "bytes": len(data), "min": min(data), "max": max(data), "sha256": digest(data),
            }
            if args.output:
                with args.output.open("xb") as fp:
                    fp.write(data)
        print(json.dumps({"request_id": job["request_id"], "planes": details}, indent=2))
    except (OSError, ValueError, EOFError) as exc:
        parser.exit(1, f"Readback failed: {exc}\n")


if __name__ == "__main__":
    main()
