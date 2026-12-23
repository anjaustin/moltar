"""Pin every native source and the actual builds before the format review."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import reservation as res
import compose
import schema
import trial

HERE, S, r, OUT = res.HERE, res.S, res.r, res.OUT
RESERVE = "e75ea3aed5fcc35344cae32da611713f0fd0d947bf0918668267600bc690caaa"
DEVICES = ("host", "san", "phone")
READERS = ("semantic3", "linked")
TOOLS = (*READERS, "structured")


def sources():
    files = ["identity.c", "identity.mk", "schema.py", "lock_build.py",
             "../checked.mk", "../Makefile", "../main.c", "../store.c", "../compose.py",
             "../reader.c", "../events.c", "../semantic.h", "../verify.h", "../structured.c",
             "../../../toolchain.mk", "../../../memory/api_json.h", "../../../memory/utf8.h"]
    return {k:r.sha(HERE/k) for k in files}


def build(lab):
    assert r.sha(OUT/"reserve.json") == RESERVE
    assert r.load(OUT/"reserve.json") == res.manifest(res.data(lab/"drop_dataset.zip")[-1])
    prev = OUT.parent/"semantic-boundary/implementation.json"
    assert r.sha(prev) == "6a5ccdef3520ec5cf8298bb0eb603394fdd94dd6a60469ed1b1ed7b559730e9d"
    prior = r.load(prev)["build"]
    ndk = "android-ndk-r27c/source.properties"
    assert r.sha(lab/ndk) == prior[ndk]
    binaries = {}
    for dev in DEVICES:
        root = lab/dev
        for k, src in compose.generate():
            assert (root/k).read_text() == src
        assert schema.generate((root/"store3.c").read_text()) == (root/"store4.c").read_text()
        for tool in TOOLS:
            digest = r.sha(root/tool)
            if dev != "san" and tool != "linked":
                folder = "android" if dev == "phone" else "host"
                assert digest == prior[folder+"/bin/"+tool.removesuffix("3")]
            binaries[f"{dev}/{tool}"] = digest
    return dict(reserve=RESERVE, source=sources(), binaries=binaries, ndk=prior[ndk])


if __name__ == "__main__":
    assert __debug__
    manifest = dict(build(Path(sys.argv[1])), utc=trial.utc())
    r.save(OUT/"implementation.json", manifest)
    print(r.sha(OUT/"implementation.json"))
