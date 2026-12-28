"""Run a separate Q4_0 greedy baseline on the devonn test handset."""
from pathlib import Path
import json
import secrets
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
HELPER = ROOT/"build/cog-to-cogs/natural/device.py"
sys.path[:0] = [str(HERE), str(HELPER.parent)]
import panel as d

HELPER_SHA = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
GGUF_SHA = "8e3ebc1c608dc8683adf8c3b3e6a40e2f4eab22aa33b908bff2ac03a1c16d796"
LLAMA_REV = "2cce9fddb7064da34bf69a8539cebd8032713011"
LIBS = ("libllama.so", "libggml.so", "libggml-base.so", "libggml-cpu.so", "libc++_shared.so")


def build(lab):
    src = ROOT/"research/llama.cpp"
    assert sp.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip() == LLAMA_REV
    assert not sp.check_output(["git", "-C", src, "status", "--short"])
    cc = lab/"android-ndk-r27d/toolchains/llvm/prebuilt/darwin-x86_64/bin/aarch64-linux-android34-clang"
    dest = lab/"android/bin"
    sp.run([cc, "-O3", "-Wall", "-Wextra", "-Werror", "-I", src/"include", "-I", src/"ggml/include",
            HERE/"moto.c", "-L", dest, "-lllama", "-lggml", "-lggml-base", "-o", dest/"fields"], check=True)
    return {k: dest/k for k in (*LIBS, "fields")}


def run(lab):
    lock = d.locked()
    assert d.sha(HELPER) == HELPER_SHA
    import device
    device.OUT = lab/"moto"
    device.OUT.mkdir(mode=0o700, exist_ok=True)
    phone = device.Device(lab)
    if phone.owner.exists():
        phone.cleanup()
        return
    rows = d.evaluation(d.panels())
    src = build(lab)
    src[device.n.GEN] = lab/device.n.GEN
    src["questions.txt"] = lab/"questions.txt"
    src["questions.txt"].write_text("".join(r["prompt"]+"\n" for r in rows))
    staged = {k: device.n.sha(v) for k, v in src.items()}
    assert staged[device.n.GEN] == GGUF_SHA and d.CAP == 24
    before = phone.snapshot()
    phone.health_check()
    secret = secrets.token_hex(24)
    remote = phone.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    phone.cfg = dict(before=before, serial=phone.serial, dir=remote, secret=secret, staged=staged)
    device.n.save(phone.owner, phone.cfg)
    results, states = [], []
    try:
        for name, path in src.items():
            phone.call("push", str(path), remote+"/"+name)
        phone.remote("chmod 700 fields")
        assert phone.inventory() == staged
        for i in range(0, len(rows), 16):
            states.append(phone.health_check())
            chunk = lab/f"chunk-{i}.json"
            if not chunk.exists():
                raw = phone.remote(f"sed -n '{i+1},{i+16}p' questions.txt | taskset c0 ./fields")
                replies = [json.loads(line) for line in raw.splitlines()]
                assert len(replies) == 16
                device.n.save(chunk, dict(staged=staged, rows=replies))
            block = d.read(chunk)
            assert block["staged"] == staged
            results.extend(block["rows"])
            print(len(results), "greedy turns", flush=True)
        assert phone.inventory() == staged
    finally:
        phone.cleanup()
    cleanup = d.read(device.OUT/"cleanup.json")
    assert cleanup["absent"] and cleanup["removed"] == staged
    record = dict(freeze=lock, staged=staged, source=d.sha(__file__), c=d.sha(HERE/"moto.c"),
                  helper=HELPER_SHA, revision=LLAMA_REV, rows=results, health=states,
                  identity=before["identity"], cleaned=True)
    with (lab/"records/handset.jsonl").open("x") as f:
        print(d.compact(record), file=f)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
