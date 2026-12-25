"""Freeze and collect the access experiment in a fresh handset directory."""
from collections import Counter
from pathlib import Path
import re
import secrets
import shlex
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from recount import receipt
from capture import PROGRAMS, phone
from prefix import block, build, cut, digest, files, index, load, save, vector

PLAN = "e27e0e1e4407b2d571fd513cba98a36b43cdac0d7b2593d7e3395e60e6e0ec79"
AUDIT = "a457d9eb9157d9b4f1a35b47bd5d2cb78ab8a5fa499699cb1059763ae02d97ba"
MASKS = (*range(16), 16, 31)
FACTORS = (0, 15, 16, 31)
HISTORY = ("answer", "questions", "private", "current")


def pins(b):
    old = HERE.parent
    assert digest(HERE/"PLAN.md") == PLAN and digest(old/"followups.json") == AUDIT
    assert digest(old/"trace.json") == load(old/"followups.json")["trace"]
    assert digest(old/"results.json") == load(old/"trace.json")["parent"]
    parent = load(old/"results.json")
    assert parent["scorer"] == digest(old/"recount.py")
    assert parent["receipt"] == receipt(b, b/"minimum-phone-01")
    return dict(plan=PLAN, audit=AUDIT, previous=parent["receipt"]["recorded"],
                source=build.sources([HERE/f for f in ("access.cpp", "run_access.py")]))


def lessons(b):
    counts, selected, t = Counter(), [], 0
    with (b/"direct-02/train/answer.credit").open("rb") as f:
        for story, row in enumerate(build.dataset(b, "train", answers=False), 1):
            source, used = row["source"], False
            for j, _ in enumerate(row["questions"], 1):
                t += 1
                at, _ = block(f, "<II")
                steps = vector(f)
                block(f, "<5I")
                if len(steps) == 1 and not used and counts[source] < 5:
                    used = True
                    counts[source] += 1
                    selected.append(dict(turn=t, story=story, question=j, source=source,
                                         sentence=at+1, position=steps[0]+1))
        assert t == 108647 and not f.read(1)
    assert len(counts) == 5 and set(counts.values()) == {5} and selected[0]["turn"] == 2
    return selected


def trials(selected):
    for row in selected:
        t = row["turn"]
        for mask in (MASKS if t == 2 else (0, 15)):
            for mode in (HISTORY if t == 2 and mask in FACTORS else ("answer",)):
                yield f"p{t}-{mask}-{mode}", f"p{t}-{mask}", mode
    for mask in (0, 15):
        yield f"reset-{mask}", f"p2-{mask}", "reset"
        yield f"cells-{mask}", f"p2-{mask}", "answer"
    yield "raw-0", "t2", "answer"
    yield "raw-15", "raw-15", "answer"
    yield "fixed", "p2-15", "fixed"


def schedule(selected):
    for row in selected:
        t = row["turn"]
        yield ["./reader", "train", f"t{t}.tape", f"t{t}", "answer", "-"]
        masks = MASKS if t == 2 else (0, 15)
        yield ["./project", "compact", f"t{t}.model", f"p{t}", *map(str, masks)]
    yield ["./project", "raw", "t2.model", "raw", "15"]
    for name, model, mode in trials(selected):
        prog = "./ripple" if name.startswith("cells-") else "./reader"
        if mode in ("private", "current", "fixed"):
            prog = "./project"
        cmd = [prog, "free", "questions.tape", name, mode, model+".model"]
        if prog == "./project":
            cmd.append("p2-0.model" if mode == "fixed" else "-")
        yield cmd


def expected(selected):
    names = ["fixed-base.bin"]
    for cmd in schedule(selected):
        prefix = cmd[3]
        if cmd[1] == "train":
            names.extend(prefix+s for s in (".bin", ".credit", ".model"))
        elif cmd[1] == "free":
            names.append(prefix+".bin")
        else:
            names.extend(f"{prefix}-{m}.model" for m in cmd[4:])
    assert len(names) == len(set(names))
    return set(names)


def headers(b):
    src = (HERE.parent/"project.cpp").read_text()
    projection, marker, _ = src.partition("\nint main(")
    assert marker
    return {"project.h": projection, "learner.h": (b/"minimum-phone-01/learner.h").read_text()}


def compile_project(b, out, ndk):
    old = load(b/"minimum-phone-01/frozen.json")["build"]
    tool = ndk/"toolchains/llvm/prebuilt/darwin-x86_64/bin"
    compiler = tool/"aarch64-linux-android34-clang++"
    assert (ndk/"source.properties").read_text() == old["ndk"]
    assert digest(tool/"clang-18") == old["clang"] and digest(tool/"lld") == old["linker"]
    for name, text in headers(b).items():
        (out/name).write_text(text)
    sets = b/"wikitext2-sets"
    deps = (out, HERE.parents[2], HERE.parents[3], b/"dialogue-02", sets, sets/"logic",
            build.SETS, build.parent(b)/"one", build.parent(b)/"run")
    target = out/"stage/project"
    sp.run([compiler, *old["flags"], *[arg for path in deps for arg in ("-iquote", path)],
            "-MMD", "-MF", out/"project.d", HERE/"access.cpp", "-o", target], check=True)
    elf = sp.check_output([tool/"llvm-readelf", "-h", "-d", target], text=True)
    assert re.search(r"Machine:\s+AArch64\b", elf)
    assert set(re.findall(r"NEEDED.*\[(.*?)\]", elf)) <= {"libm.so", "libdl.so", "libc.so"}
    paths = shlex.split((out/"project.d").read_text().replace("\\\n", " ").split(": ", 1)[1])
    deps = {Path(p).resolve() for p in paths}
    prior = {build.ROOT/k for k in old["dependencies"]["project"]}
    assert deps == (prior-{HERE.parent/"project.cpp"}) | {HERE/"access.cpp", out/"project.h", out/"learner.h"}


def prepare(b, out, ndk):
    lock = pins(b)
    chosen = lessons(b)
    stage = out/"stage"
    out.mkdir(mode=0o700)
    stage.mkdir()
    for name in ("reader", "ripple", "clock", "questions.tape"):
        (stage/name).write_bytes((b/"minimum-phone-01/stage"/name).read_bytes())
    compile_project(b, out, ndk)
    source = index(b/"direct-02/train/answer.tape", 0)
    for row in chosen:
        t = row["turn"]
        cut(source, "answer", 1, stage/f"t{t}.tape", t-1)
    save(out/"frozen.json", dict(pins=lock, lessons=chosen, staged=files(stage), commands=list(schedule(chosen))))
    check(b, out)
    print("Frozen", len(chosen), "one-turn lessons,", len(list(trials(chosen))),
          "passes,", len(expected(chosen)), "outputs:", digest(out/"frozen.json"))


def check(b, out):
    meta = load(out/"frozen.json")
    assert meta["pins"] == pins(b)
    chosen = meta["lessons"]
    assert chosen == lessons(b) and meta["commands"] == list(schedule(chosen))
    assert all((out/k).read_text() == v for k, v in headers(b).items())
    staged = meta["staged"]
    assert staged == files(out/"stage")
    assert set(staged) == set(PROGRAMS) | {"questions.tape"} | {f't{x["turn"]}.tape' for x in chosen}
    prior = load(HERE.parent/"results.json")["receipt"]["staged"]
    assert all(prior[k] == staged[k] for k in ("reader", "ripple", "clock", "questions.tape"))
    assert staged["t2.tape"] == prior["single.tape"]
    return meta


def collect(b, out):
    meta = check(b, out)
    paths = expected(meta["lessons"])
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
    # Reserve exactly the flat output names in the archived helper's inventory.
    allowed = {**meta["staged"], **dict.fromkeys(paths)}
    d.cfg = dict(before=before, serial=d.serial, dir=directory, secret=secret, staged=allowed)
    save(d.owner, d.cfg)
    readings = []
    try:
        for name in meta["staged"]:
            d.call("push", str(out/"stage"/name), directory+"/"+name)
        d.remote("chmod 700 "+" ".join(PROGRAMS))
        assert d.inventory() == meta["staged"]
        for cmd in meta["commands"]:
            state = d.health_check()
            lines = d.remote("./clock "+shlex.join(cmd)).decode().splitlines()
            elapsed, rss = map(int, lines[-1].split())
            assert elapsed > 0 and rss > 0
            if cmd[1] in ("compact", "raw"):
                assert len(lines) == 1
            else:
                actual = 7983 if cmd[1] == "free" else 1
                assert lines[:-1] == [f"{cmd[3]}: {actual} committed"]
            readings.append(dict(cmd=cmd, elapsed_ns=elapsed, peak_kib=rss, state=state))
        inventory = d.inventory()
        assert set(inventory) == set(allowed)
        assert all(inventory[k] == v for k, v in meta["staged"].items())
        for name in sorted(paths):
            with (logs/name).open("xb") as f:
                f.write(d.remote("cat "+name))
            assert digest(logs/name) == inventory[name]
        save(out/"recorded.json", dict(setup=digest(out/"setup.json"), readings=readings, logs=files(logs)))
    finally:
        d.cleanup()
    assert load(out/"cleanup.json")["removed"] == inventory and check(b, out) == meta
    print("Sealed", len(paths), "phone outputs:", digest(out/"recorded.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 5):
        sys.exit("python -IB run_access.py prepare|collect|cleanup BUILD_ROOT CAPTURE [NDK]")
    root, dest = [Path(s).resolve() for s in sys.argv[2:4]]
    if sys.argv[1] == "prepare" and len(sys.argv) == 5:
        prepare(root, dest, Path(sys.argv[4]).resolve())
    elif sys.argv[1] == "collect" and len(sys.argv) == 4:
        collect(root, dest)
    elif sys.argv[1] == "cleanup" and (dest/"owner.json").exists():
        phone(root, dest).cleanup()
    else:
        sys.exit("invalid action or missing ownership record")
