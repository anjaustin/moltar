"""Train, project and reload the corrected reader in a private Android directory."""
from pathlib import Path
import re
import secrets
import shlex
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prefix import build, digest, files, load, lock, save

PARENT = "1545dee216cb388775be419e70e39f47b106bbd71947903005d0a865940f734f"
HELPER = "5ba601719192eee3cf5a3798bc34c4fdee00a107abd4a4bf33ba884f0ad087e1"
CELLS = "f65dfc3c8434d9b4bb7360594899f0c738ceccee04e80a2ac3d1f777b562c8a7"
PROGRAMS = ("reader", "ripple", "project", "clock")
TRAIN = {"blank": "answer-0", "single": "single-1", "cells": "single-1"}
MASKS = ("neither", "attention", "opening", "word", "shared", "compact")
MODELS = ("blank", "single", *MASKS, "cells", "cells-compact")
PASSES = ("immediate", "reset", "normal")


def inputs(b):
    ref = HERE.parent/"results.json"
    assert digest(ref) == PARENT
    minimum = load(ref)
    run, first = b/"direct-02", b/"minimum-01"
    assert lock(b, b/"dialogue-02", run) == minimum["inputs"]
    assert digest(first/"sealed.json") == minimum["batches"][0]["sealed"]
    sealed = load(first/"sealed.json")
    assert sealed["frozen"] == digest(first/"frozen.json")
    assert load(first/"frozen.json")["single_turn"] == 2
    for folder in set(TRAIN.values()):
        for name in ("input.tape", "fit.model", "fit.credit", "fit.bin", "normal.bin", "reset.bin"):
            path = folder+"/"+name
            assert digest(first/"records"/path) == sealed["files"][path]
    assert digest(run/"cells/matched.json") == CELLS
    for name in ("aligned.cpp", "features.h", "votes.h"):
        assert digest(run/"cells"/name) == load(run/"cells/matched.json")["files"][name]
    assert digest(run/"cells/aligned.cpp") == digest(run/"train/aligned.cpp")
    assert digest(b/"natural/device.py") == HELPER
    src = [HERE/f for f in ("PLAN.md", "capture.py", "project.cpp", "clock.cpp")]
    src += [build.ROOT/"tools/android"/f for f in ("adb", "platform-tools/adb")]
    return dict(parent=PARENT, cells=CELLS, helper=HELPER, sources=build.sources(src))


def compile_all(b, ndk, out):
    props = (ndk/"source.properties").read_text()
    assert "Pkg.Revision = 27.3.13750724\n" in props
    tool = ndk/"toolchains/llvm/prebuilt/darwin-x86_64/bin"
    compiler = tool/"aarch64-linux-android34-clang++"
    flags = [*build.FLAGS, "-static-libstdc++"]
    reader, sets = b/"direct-02", b/"wikitext2-sets"
    source = reader/"train/aligned.cpp"
    head, marker, _ = source.read_text().partition("\nint main(")
    assert marker
    (out/"learner.h").write_text(head)
    paths = (out, HERE.parents[1], HERE.parents[2], b/"dialogue-02", sets, sets/"logic",
             build.SETS, build.parent(b)/"one", build.parent(b)/"run")
    # Android libc itself imports <features.h>. The local header is for quoted includes only.
    includes = [item for p in paths for item in ("-iquote", p)]
    sources = (source, reader/"cells/aligned.cpp", HERE/"project.cpp", HERE/"clock.cpp")
    dependencies = {}
    for name, path in zip(PROGRAMS, sources, strict=True):
        dest, deps = out/"stage"/name, out/(name+".d")
        sp.run([compiler, *flags, *includes, "-MMD", "-MF", deps, path, "-o", dest], check=True)
        headers = shlex.split(deps.read_text().replace("\\\n", " ").split(": ", 1)[1])
        dependencies[name] = build.sources([Path(p).resolve() for p in headers if Path(p).resolve() != out/"learner.h"])
        if name in ("reader", "ripple"):
            folder = reader/"cells" if name == "ripple" else HERE.parents[1]
            assert all(str(folder/f) in headers for f in ("features.h", "votes.h"))
        elf = sp.check_output([tool/"llvm-readelf", "-h", "-d", dest], text=True)
        assert re.search(r"Machine:\s+AArch64\b", elf)
        assert set(re.findall(r"NEEDED.*\[(.*?)\]", elf)) <= {"libdl.so", "libm.so", "libc.so"}
    return dict(ndk=props, compiler=sp.check_output([compiler, "--version"], text=True).splitlines()[0],
                clang=digest(compiler.parent/"clang-18"), linker=digest(tool/"lld"), flags=flags,
                dependencies=dependencies, learner=digest(out/"learner.h"))


def commands():
    for name in TRAIN:
        exe = "./ripple" if name == "cells" else "./reader"
        tape = "blank.tape" if name == "blank" else "single.tape"
        yield [exe, "train", tape, name, "answer", "-"]
    yield ["./project", "single.model"]
    for name in MODELS:
        exe = "./ripple" if name.startswith("cells") else "./reader"
        model = "compact" if name == "cells-compact" else name
        for mode in PASSES:
            tape = "immediate.tape" if mode == "immediate" else "questions.tape"
            arm = "reset" if mode == "reset" else "answer"
            yield [exe, "free", tape, name+"-"+mode, arm, model+".model"]


def outputs():
    training = {name+"."+s for name in TRAIN for s in ("bin", "model", "credit")}
    return training | {name+".model" for name in MASKS} | {n+"-"+m+".bin" for n in MODELS for m in PASSES}


def prepare(b, out, ndk):
    pins = inputs(b)
    out.mkdir(mode=0o700)
    stage = out/"stage"
    stage.mkdir()
    binary = compile_all(b, ndk, out)
    for name in ("blank", "single"):
        source = b/"minimum-01/records"/TRAIN[name]/"input.tape"
        (stage/(name+".tape")).write_bytes(source.read_bytes())
    prompt = b/"direct-02/free/questions.tape"
    (stage/"questions.tape").write_bytes(prompt.read_bytes())
    row = build.dataset(b, "train", answers=False)[0]
    with (stage/"immediate.tape").open("xb") as f:
        build.write(f, [1])
        build.send(f, build.tokens(row["story"]))
        build.write(f, [1])
        build.send(f, build.tokens(row["questions"][1]))
        build.write(f, [0])
    assert (stage/"single.tape").read_bytes().startswith((stage/"immediate.tape").read_bytes()[:-4])
    assert inputs(b) == pins
    save(out/"frozen.json", dict(inputs=pins, build=binary, staged=files(stage), commands=list(commands())))
    check(b, out)
    print("Frozen Android build and tapes:", digest(out/"frozen.json"))


def check(b, out):
    meta = load(out/"frozen.json")
    assert meta["inputs"] == inputs(b) and meta["commands"] == list(commands())
    src = meta["build"]
    assert digest(out/"learner.h") == src["learner"]
    assert (out/"learner.h").read_text() == (b/"direct-02/train/aligned.cpp").read_text().partition("\nint main(")[0]
    for group in src["dependencies"].values():
        assert all(digest(build.ROOT/f) == h for f, h in group.items())
    staged = meta["staged"]
    assert staged == files(out/"stage")
    assert set(staged) == set(PROGRAMS) | {"immediate.tape", "single.tape", "blank.tape", "questions.tape"}
    assert staged["questions.tape"] == digest(b/"direct-02/free/questions.tape")
    for name in ("blank", "single"):
        assert staged[name+".tape"] == digest(b/"minimum-01/records"/TRAIN[name]/"input.tape")
    return meta


def phone(b, out):
    assert digest(b/"natural/device.py") == HELPER
    sys.path.insert(0, str(b/"natural"))
    import device
    device.OUT = out

    class ReaderPhone(device.Device):
        def inventory(self):
            assert not self.remote(r"find . -mindepth 1 \( ! -type f -o ! -user shell -o -type l \) -print")
            names = self.remote("find . -mindepth 1 -type f -print").decode().splitlines()
            paths = sorted(p[2:] for p in names if p != "./.owner")
            assert set(paths) <= set(self.cfg["staged"]) | outputs()
            if not paths:
                return {}
            lines = self.remote("sha256sum "+" ".join(paths)).decode().splitlines()
            actual = {p: h for h, p in (s.split() for s in lines)}
            assert set(actual) == set(paths)
            return actual

        def stop(self):
            # No services, background jobs or forwards are created by this study.
            assert not self.remote('''for pid in $(pidof reader ripple project clock); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')

    d = ReaderPhone(out)
    assert d.shell("getprop ro.product.cpu.abi") == "arm64-v8a"
    assert d.call("get-devpath").startswith(b"usb:")
    return d


def collect(b, out):
    meta = check(b, out)
    d = phone(b, out)
    assert not d.owner.exists() and not (out/"setup.json").exists()
    before = d.snapshot()
    save(out/"setup.json", dict(frozen=digest(out/"frozen.json"), state=d.health_check()))
    logs = out/"logs"
    logs.mkdir()
    secret = secrets.token_hex(24)
    directory = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before, serial=d.serial, dir=directory, secret=secret, staged=meta["staged"])
    save(d.owner, d.cfg)
    readings = []
    try:
        for name in meta["staged"]:
            d.call("push", str(out/"stage"/name), directory+"/"+name)
        d.remote("chmod 700 "+" ".join(PROGRAMS))
        assert d.inventory() == meta["staged"]
        for cmd in commands():
            state = d.health_check()
            lines = d.remote("./clock "+shlex.join(cmd)).decode().splitlines()
            elapsed, rss = map(int, lines[-1].split())
            assert elapsed > 0 and rss > 0
            if cmd[0] == "./project":
                assert len(lines) == 1
            else:
                count = 7983 if cmd[2] == "questions.tape" else int(cmd[2] != "blank.tape")
                assert lines[:-1] == [f"{cmd[3]}: {count} committed"]
            readings.append(dict(cmd=cmd, elapsed_ns=elapsed, peak_kib=rss, state=state))
        actual = d.inventory()
        assert set(actual) == set(meta["staged"]) | outputs()
        assert all(actual[p] == v for p, v in meta["staged"].items())
        for name in sorted(outputs()):
            with (logs/name).open("xb") as f:
                f.write(d.remote("cat "+name))
            assert digest(logs/name) == actual[name]
        save(out/"recorded.json", dict(setup=digest(out/"setup.json"), readings=readings, logs=files(logs)))
    finally:
        d.cleanup()
    assert check(b, out) == meta
    assert load(out/"cleanup.json")["removed"] == actual
    print("Sealed", len(outputs()), "phone outputs:", digest(out/"recorded.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 5):
        sys.exit("python -IB capture.py prepare|collect|cleanup BUILD_ROOT OUTPUT [NDK]")
    root, dest = map(lambda s: Path(s).resolve(), sys.argv[2:4])
    if sys.argv[1] == "prepare" and len(sys.argv) == 5:
        prepare(root, dest, Path(sys.argv[4]).resolve())
    elif sys.argv[1] == "collect" and len(sys.argv) == 4:
        collect(root, dest)
    elif sys.argv[1] == "cleanup" and (dest/"owner.json").is_file():
        phone(root, dest).cleanup()
    else:
        sys.exit("invalid action, arguments or missing ownership record")
