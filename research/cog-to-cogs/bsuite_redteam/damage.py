"""Challenge the actual recount CLIs on disposable, independently damaged copies."""
import argparse
from pathlib import Path
import shutil
from struct import pack_into
import subprocess
import sys
import tempfile
import zlib

ROOT = Path(__file__).resolve().parents[1]


def challenge(name, raw):
    def run(directory, bad=None, optimized=False):
        args = [sys.executable, "-IBSO" if optimized else "-IBS",
                ROOT / name / "recount.py", directory]
        result = subprocess.run(args, text=True, capture_output=True)
        if bad is None:
            result.check_returncode()
        elif not result.returncode or bad not in result.stderr:
            raise RuntimeError((name, bad, result.returncode, result.stderr[-400:]))

    run(raw)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp) / name
        shutil.copytree(raw, work)
        # Fresh runs have no local seal. Test verification without its help.
        seal = work / "SHA256SUMS"
        if seal.exists():
            seal.unlink()
        row = sorted(work.glob("*/csv/*.csv"))[0]
        lines = row.read_bytes().splitlines(keepends=True)
        trace = work / ("learn/1.zlib" if name == "memory_len" else "alternating/10.zlib")
        packed = trace.read_bytes()
        changed = bytearray(zlib.decompress(packed))
        changed[-1] ^= 1
        inventory = "Evidence file set mismatch"
        framing = "Wrong trace digest, length or stream framing"
        csv = "CSV files differ"
        tests = [
            (work / "results.json", b'{"arms":{}}\n', "published results.json"),
            (row, b"".join(lines[:1]+lines[2:]), csv),
            (row, b"".join(lines[:2]+lines[1:]), csv),
            (row, b"".join(lines[:1]+lines[1:3][::-1]+lines[3:]), csv),
            (row, lines[0]+b"0,"+lines[1].split(b",", 1)[1]+b"".join(lines[2:]), csv),
            (row, lines[0].replace(b"steps", b"steps,steps")+b"".join(lines[1:]), csv),
            (row, None, inventory),
            (work / "extra.zlib", packed, inventory),
            (trace, packed[:-1], framing),
            (trace, packed+b"extra", framing),
            (trace, packed+zlib.compress(b""), framing),
            (trace, zlib.compress(changed), framing),
            (seal, b"", "Local evidence manifest"),
        ]
        if name == "memory_len":
            tests.append((work / "cues.txt", b"", "published cues.txt"))
        else:
            block = work / "linked/10-block.zlib"
            tests.append((block, block.read_bytes()+b"x", framing))
        for path, content, diagnostic in tests:
            prior = path.read_bytes() if path.exists() else None
            if content is None:
                path.unlink()
            else:
                path.write_bytes(content)
            run(work, diagnostic)
            if prior is None:
                path.unlink()
            else:
                path.write_bytes(prior)
        run(work, "require Python assertions", optimized=True)
    run(raw)
    print(name, len(tests), "damaged recordings and -O rejected; originals passed twice")


def test_cuts():
    """Both a silent reporter and an active site without copies are invalid cuts."""
    sys.path.insert(0, str(ROOT / "deep_sea"))
    from replay import Layout, RECORD, export

    with tempfile.TemporaryDirectory() as temp:
        clock = Path(temp) / "clock"
        subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                        ROOT / "deep_sea/arrival.c", "-o", clock], check=True)
        layout = Layout(2, "linked")
        trace = RECORD.pack(0, 0., 0)
        clean = export(layout, trace)
        if subprocess.check_output([clock], input=clean) != b"\0":
            raise RuntimeError("Unexpected initial taps")
        no_copies = bytearray(clean)
        pack_into("<I", no_copies, -16, 0)  # Site 0 fires at tick 0.
        for job in (export(layout, trace, cut=0), no_copies):
            result = subprocess.run([clock], input=job, capture_output=True)
            if result.returncode != 1 or result.stdout or b"Invalid schedule" not in result.stderr:
                raise RuntimeError("Invalid cut went undetected")
        print("C11 clock rejected both ineffective cuts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory_len", type=Path)
    parser.add_argument("deep_sea", type=Path)
    args = parser.parse_args()
    challenge("memory_len", args.memory_len)
    challenge("deep_sea", args.deep_sea)
    test_cuts()
