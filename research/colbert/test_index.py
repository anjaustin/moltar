"""Model-free publication and reader checks; fake tools emit deterministic rows."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile


def test(rag, base):
    index = base / "index"
    manifest = index / "manifest.txt"
    source = base / "text"
    source.write_text("A passage.\nThe second line stays attached.")
    model = base / "model"
    model.write_bytes(b"fixture")
    tokenizer = base / "llama-tokenize"
    tokenizer.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
text = Path(sys.argv[sys.argv.index('-f')+1]).read_text()
if '--no-bos' in sys.argv:
    print([7] + [t for i in range(32) for t in (500+i,7)])
else:
    assert text.startswith(('[D] ', '[Q] '))
    print([1]*513 if len(text.encode()) > 800 else [1,2,3,500])
""")
    embed = base / "llama-embedding"
    embed.write_text("""#!/usr/bin/env python3
import os, sys
import signal
from pathlib import Path
text = Path(sys.argv[sys.argv.index('-f')+1]).read_text()
assert sys.argv[sys.argv.index('--embd-separator')+1] not in text
if 'OCCUPY' in os.environ:
    Path(os.environ['OCCUPY']).write_bytes(b'other writer')
if 'INTERRUPT' in os.environ:
    os.kill(os.getppid(), signal.SIGKILL)
    sys.exit(0)
n = 4 + text.count('<|im_end|>')
if text.startswith('[Q] '): assert n == 32
for i in range(n - int(os.environ.get('SHORT',0))):
    print('1'+' 0'*127)
""")
    for tool in (embed, tokenizer):
        tool.chmod(0o700)

    def call(op="ingest", code=0, **extra):
        r = sp.run([rag, op, source, index, embed, model], capture_output=True, timeout=20,
                   env=dict(os.environ, TMPDIR=str(base), **extra))
        assert r.returncode == code, (op, r.returncode, r.stderr)
        return r.stdout

    def snapshot():
        return {p.name: p.read_bytes() for p in index.iterdir() if p.name != ".ingest.lock"}

    def reject(**extra):
        old = snapshot()
        call(code=1, **extra)
        assert old == snapshot()

    with ThreadPoolExecutor(2) as pool:
        assert len(set(pool.map(lambda _: call(), range(2)))) == 2
    assert manifest.read_text() == "2\n"
    assert (index/"chunk_0.emb").stat().st_size == 24 + 3*128
    assert call("query").splitlines() == [b"1|32000000|0", b"2|32000000|1"]
    text = source.read_bytes()
    result = sp.check_output([rag, "query", source, index, embed, model, "1", "--snapshot"],
                             env=dict(os.environ, TMPDIR=str(base)), timeout=20)
    assert result == f"MOLTAR1|2\n1|32000000|0|{len(text)}\n".encode() + text + b"\n"
    initial = snapshot()
    for count in (b"broken\n", b"1\n", b"3", b"0", b"2\0", b""):
        manifest.write_bytes(count)
        reject()
    manifest.unlink()
    reject()
    manifest.write_bytes(initial["manifest.txt"])
    for name in ("chunk_2.txt", "chunk_2.emb", "chunk_8.txt", "chunk_00.txt"):
        orphan = index/name
        orphan.write_bytes(b"orphan")
        reject()
        orphan.unlink()
    for name in ("chunk_0.txt", "chunk_1.emb"):
        path = index/name
        path.unlink()
        reject()
        call("query", 1)
        path.symlink_to(source)
        reject()
        path.unlink()
        path.write_bytes(initial[name][:-1] + b"!")
        reject()
        call("query", 1)
        path.write_bytes(initial[name])
    reject(SHORT="1")
    model.write_bytes(b"different checkpoint")
    reject()
    call("query", 1)
    model.write_bytes(b"fixture")
    # This path becomes occupied *after* validation. Roll back the linked
    # text but leave the competing embedding and every committed byte alone.
    taken = index/"chunk_2.emb"
    call(code=1, OCCUPY=str(taken))
    assert taken.read_bytes() == b"other writer"
    taken.unlink()
    assert snapshot() == initial
    assert call("query").splitlines()[0] == b"1|32000000|0"
    # A killed staging process leaves its private workspace. It must not
    # change the published prefix or reserve an ID for the next writer.
    call(code=-9, INTERRUPT="1")
    stages = list(index.glob(".ingest-*"))
    assert len(stages) == 1 and stages[0].is_dir()
    assert all((index/name).read_bytes() == data for name, data in initial.items())
    assert call().startswith(b"2|") and manifest.read_text() == "3\n"
    # Model the on-disk state after death between linking a pair and
    # renaming its manifest. Fail closed on both reads and writes.
    manifest.write_text("2\n")
    unchanged = {p.name: p.read_bytes() for p in index.iterdir() if p.is_file()}
    call(code=1)
    call("query", 1)
    assert {p.name: p.read_bytes() for p in index.iterdir() if p.is_file()} == unchanged
    index = base/"dense"
    source.write_text("木" * 511)
    assert len(call().splitlines()) == 2
    assert b"".join((index/f"chunk_{i}.txt").read_bytes() for i in range(2)) == source.read_bytes()
    # The mock tokenizer forces a split over 796 bytes. Whitespace on either
    # side of a recursive cut must never become a retrievable passage.
    index = base/"padded"
    for text in ("x1"*310 + " "*640, "y2"*410 + "\t "*340, "木"*320 + " "*600):
        source.write_text(text)
        ids = [int(row.split(b"|")[0]) for row in call().splitlines()]
        chunks = [(index/f"chunk_{i}.txt").read_bytes() for i in ids]
        assert chunks and all(chunk.strip() for chunk in chunks), ids
        assert b"".join(chunks).rstrip() == text.encode().rstrip()
    source.write_text(" \t\r\n"*200)
    reject()
    # Nonbreaking spaces occur in copied HTML and tabular data. Whitespace
    # alone must not become a passage, including across a UTF-8 byte cut.
    source.write_text("\u00a0\u2009\u3000"*300)
    reject()
    for padding in ("\t "*440, "\u00a0"*440):
        source.write_text("x1"*245 + padding)
        rows = call().splitlines()
        assert len(rows) == 1, rows  # payload fits after removing padding
        idx = int(rows[0].split(b"|")[0])
        assert (index/f"chunk_{idx}.txt").read_text().rstrip() == "x1"*245
    source.write_text("What was indexed?")
    assert len(call("query").splitlines()) == min(5, int((index/"manifest.txt").read_text()))
    # Low-level search may retry a legacy text embedding only from byte zero.
    # A pipe with a bad 24-byte header and a valid suffix cannot be rewound.
    legacy = base/"legacy"
    legacy.mkdir()
    row = b"1" + b" 0"*127 + b"\n"
    query = base/"query.emb"
    query.write_bytes(row)
    chunk = legacy/"chunk_0.emb"
    chunk.write_bytes(row)
    cmd = [rag, "search", query, legacy, "1", "1"]
    assert sp.check_output(cmd, timeout=10) == b"1|1000000|0\n"
    chunk.unlink()
    chunk.symlink_to("/dev/stdin")
    result = sp.run(cmd, input=b"X"*24 + row, capture_output=True, timeout=10)
    assert result.returncode == 1 and not result.stdout
    print("PASS: parallel writers, invalid manifests, orphans, mismatched model, corruption, rollback")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O; checks use assertions")
    with tempfile.TemporaryDirectory() as d:
        test(Path(sys.argv[1]).resolve(), Path(d))
