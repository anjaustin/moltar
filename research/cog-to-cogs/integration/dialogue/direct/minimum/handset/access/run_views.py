"""Keep live question and reply evidence; also present the current question alone."""
from collections import Counter
from pathlib import Path
import secrets
import shlex
import subprocess as sp
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crosscheck import once
from score_access import HERE, Evidence, sealed
from run_access import headers, phone
from prefix import block, build, cut, digest, files, index, load, save, vector
from attention import weak_target

PREVIOUS = "5194d748f031d76b1a926ad2019fee0f55e3bdac09449e622009998a40a20878"
MODES = ("original", "lexical", "live", "split")


def census(b):
    one = b/"minimum-once-01"
    assert digest(one/"recorded.json") == load(HERE.parents[1]/"results.json")["once"]["recorded"]
    assert files(one/"trials") == load(one/"recorded.json")["records"]
    counts, stories, chosen, t = Counter(), Counter(), [], 0
    with (one/"trials/feedback.bin").open("rb") as f:
        for i, row in enumerate(build.dataset(b, "train"), 1):
            src, used = row["source"], False
            mem = Evidence(row["story"])
            for j, (q, text) in enumerate(zip(row["questions"], row["answers"]["input_text"], strict=True), 1):
                t += 1
                target, _ = block(f, "<II")
                steps = vector(f)
                writes, *_ = block(f, "<5I")
                if len(steps) != 1:
                    continue
                assert target == weak_target(mem.lines, build.tokens(text)) and writes == 2*(target != 0)
                old = mem.prompt(build.tokens(q), "reset")[0]
                sign = int(old == target)-int(old == 0)
                counts["unchanged" if not target else {1: "positive", -1: "negative", 0: "other"}[sign]] += 1
                if not used:
                    used = True
                    stories[src] += 1
                    if t == 2 or 5 < stories[src] <= 10:
                        chosen.append(dict(turn=t, story=i, question=j, source=src, sign=sign))
        assert not f.read(1) and t == 108647
    assert sum(counts.values()) == 24681 and chosen[0]["turn"] == 2
    assert len(chosen) == 26 and set(Counter(x["source"] for x in chosen[1:]).values()) == {5}
    return dict(counts=counts, lessons=chosen)


def pins(b):
    assert digest(HERE/"results.json") == PREVIOUS
    parent = load(HERE/"results.json")
    meta, receipt = sealed(b, b/"access-phone-01")
    assert parent["receipt"] == receipt
    study = census(b)
    assert not {x["story"] for x in meta["lessons"]} & {x["story"] for x in study["lessons"][1:]}
    return dict(parent=PREVIOUS, **study, sources=build.sources(
        [HERE/k for k in ("VIEWS.md", "views.cpp", "run_views.py", "score_access.py", "crosscheck.py")]))


def modes(t):
    return MODES+("fresh-q", "fresh-lex") if t == 2 else MODES


def commands(info):
    for lesson in info["lessons"]:
        t = lesson["turn"]
        yield ["./reader", "train", f"t{t}.tape", f"t{t}", "answer", "-"]
        yield ["./project", f"t{t}", *modes(t)]


def outputs(info):
    paths = set()
    for row in info["lessons"]:
        t = row["turn"]
        paths.update(f"t{t}"+s for s in (".bin", ".model", ".credit", "-compact.model"))
        paths.update(f"t{t}-{m}.bin" for m in modes(t))
    return paths


def source(b):
    src = headers(b)
    src["learner.h"] = once(src["learner.h"], "Reply forecast(const Question &q,",
                            "template<class Query> Reply forecast(const Query &q,")
    return src


def prepare(b, out, ndk):
    info = pins(b)
    out.mkdir(mode=0o700)
    stage = out/"stage"
    stage.mkdir()
    for k in ("reader", "clock", "questions.tape"):
        (stage/k).write_bytes((b/"minimum-phone-01/stage"/k).read_bytes())
    for name, text in source(b).items():
        (out/name).write_text(text)
    old = load(b/"minimum-phone-01/frozen.json")["build"]
    tools = ndk/"toolchains/llvm/prebuilt/darwin-x86_64/bin"
    assert digest(tools/"clang-18") == old["clang"] and digest(tools/"lld") == old["linker"]
    assert (ndk/"source.properties").read_text() == old["ndk"]
    s = b/"wikitext2-sets"
    paths = (out, HERE.parents[2], HERE.parents[3], b/"dialogue-02", s, s/"logic",
             build.SETS, build.parent(b)/"one", build.parent(b)/"run")
    sp.run([tools/"aarch64-linux-android34-clang++", *old["flags"],
            *[x for d in paths for x in ("-iquote", d)], "-MMD", "-MF", out/"views.d",
            HERE/"views.cpp", "-o", stage/"project"], check=True)
    included = shlex.split((out/"views.d").read_text().replace("\\\n", " ").split(": ", 1)[1])
    expected = {build.ROOT/k for k in old["dependencies"]["project"]} - {HERE.parent/"project.cpp"}
    assert set(map(Path, included)) == expected | {out/"learner.h", out/"project.h", HERE/"views.cpp"}
    tape = index(b/"direct-02/train/answer.tape", 0)
    for row in info["lessons"]:
        t = row["turn"]
        cut(tape, "answer", 1, stage/f"t{t}.tape", t-1)
    save(out/"frozen.json", dict(inputs=info, staged=files(stage), commands=list(commands(info))))
    check(b, out)
    print("Frozen:", digest(out/"frozen.json"), info["counts"], "files", len(outputs(info)))


def check(b, out):
    meta = load(out/"frozen.json")
    info, staged = meta["inputs"], meta["staged"]
    assert info == pins(b) and meta["commands"] == list(commands(info))
    assert all((out/name).read_text() == text for name, text in source(b).items())
    assert files(out/"stage") == staged
    assert set(staged) == {"reader", "project", "clock", "questions.tape"} | {f't{r["turn"]}.tape' for r in info["lessons"]}
    for k in ("reader", "clock", "questions.tape", "t2.tape"):
        assert staged[k] == digest(b/"access-phone-01/stage"/k)
    return meta


def collect(b, out):
    meta = check(b, out)
    paths = outputs(meta["inputs"])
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
    allow = {**meta["staged"], **dict.fromkeys(paths)}
    d.cfg = dict(before=before, serial=d.serial, dir=directory, secret=secret, staged=allow)
    save(d.owner, d.cfg)
    readings = []
    try:
        for name in meta["staged"]:
            d.call("push", str(out/"stage"/name), directory+"/"+name)
        d.remote("chmod 700 reader project clock")
        assert d.inventory() == meta["staged"]
        for cmd in meta["commands"]:
            state = d.health_check()
            lines = d.remote("./clock "+shlex.join(cmd)).decode().splitlines()
            elapsed, rss = map(int, lines[-1].split())
            assert elapsed > 0 and rss > 0
            assert lines[:-1] == ([f"{cmd[3]}: 1 committed"] if cmd[0] == "./reader" else [])
            readings.append(dict(cmd=cmd, elapsed_ns=elapsed, peak_kib=rss, state=state))
        actual = d.inventory()
        assert set(actual) == set(allow) and all(actual[k] == v for k, v in meta["staged"].items())
        for name in sorted(paths):
            with (logs/name).open("xb") as f:
                f.write(d.remote("cat "+name))
            assert digest(logs/name) == actual[name]
        save(out/"recorded.json", dict(setup=digest(out/"setup.json"), readings=readings, logs=files(logs)))
    finally:
        d.cleanup()
    assert load(out/"cleanup.json")["removed"] == actual and check(b, out) == meta
    print("Sealed", len(paths), "outputs:", digest(out/"recorded.json"))


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) not in (4, 5):
        sys.exit("python -IB run_views.py prepare|collect|cleanup BUILD_ROOT CAPTURE [NDK]")
    root, dest = [Path(p).resolve() for p in sys.argv[2:4]]
    if sys.argv[1] == "prepare" and len(sys.argv) == 5:
        prepare(root, dest, Path(sys.argv[4]).resolve())
    elif sys.argv[1] == "collect" and len(sys.argv) == 4:
        collect(root, dest)
    elif sys.argv[1] == "cleanup" and (dest/"owner.json").exists():
        phone(root, dest).cleanup()
    else:
        sys.exit("invalid arguments or missing ownership record")
