"""Android replication; uses the pinned owner and cleanup checks from study 8."""
from pathlib import Path
import argparse
import json
import re
import secrets
import shlex
import subprocess as sp
import sys

import run as r


def device(lab, out, serial):
    assert r.sha(r.HELPER) == r.HELPER_SHA
    sys.path.insert(0, str(r.HELPER.parent))
    import device as helper
    helper.OUT = out

    class Phone(helper.Device):
        def inventory(self):
            assert not self.remote(r"find . -mindepth 1 \( ! -user shell -o -type l \) -print")
            paths = [s[2:] for s in self.remote("find . -type f -print").decode().splitlines() if s != "./.owner"]
            for f in paths:
                assert re.fullmatch("[a-zA-Z0-9+._/-]+", f) and ".." not in f
                assert f in self.cfg["staged"] or re.fullmatch(
                    r"server.pid|\d{1,3}-(shadow|stream|json|release|cli)\.(trace|v3|v3\.lock)", f), f
            hashes = {}
            for i in range(0, len(paths), 250):
                for line in self.remote("sha256sum "+" ".join(paths[i:i+250])).decode().splitlines():
                    h, f = line.split()
                    hashes[f] = h
            return hashes

        def stop(self):
            self.remote('''if test -f server.pid; then
  pid=$(cat server.pid)
  case "$pid" in *[!0-9]*|"") exit 1 ;; esac
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then
    case "$(readlink /proc/$pid/exe)" in
      "$PWD/verified-server"|"$PWD/moltar-server") kill -TERM "$pid" ;;
    esac
  fi
fi''')

        def cleanup(self):
            assert not self.remote('''for pid in $(pidof verified-server moltar-server); do
  if test "$(readlink /proc/$pid/cwd)" = "$PWD"; then echo "$pid"; fi
done''')
            super().cleanup()

        def post(self, case, arm):
            name = f"{case['i']}-{arm}"
            local, port = (int(x.split(":")[1]) for x in self.cfg["link"])
            auth = self.cfg["secret"]
            args = shlex.join([r.GEN, *r.options(case, arm, name)])
            init = f"cp inputs/{case['i']}/seed {name}.v3\n" if case["history"] else ""
            if arm == "cli":
                raw = self.remote(init+f"taskset c0 ./moltar-agent {args} --prompt "+
                                  shlex.quote(case["question"])+f" 2>{name}.trace")
                trace = self.remote(f"cat {name}.trace")
                row = dict(stdout=raw.decode(), verification=json.loads(
                    trace.split(b"[moltar] verification=")[1].splitlines()[0]))
            else:
                exe = "moltar-server" if arm == "release" else "verified-server"
                cmd = init + f'''echo $$ > server.pid
export MOLTAR_TOKEN={auth}
exec taskset c0 ./{exe} {args} -p {port} > {name}.trace'''
                with sp.Popen([*self.adb, "shell", "-T", self.script(cmd)], stdout=sp.PIPE, stderr=sp.STDOUT) as p:
                    try:
                        row = r.request(case, arm, p, local, port, auth)
                    finally:
                        self.stop()
                        p.communicate(timeout=45)
                assert not p.returncode
                if arm != "release":
                    row["trace"] = json.loads(self.remote(f"cat {name}.trace"))
            return dict(row, snapshot=self.remote(f"cat {name}.v3").hex(), i=case["i"], arm=arm)

    d = Phone(lab)
    assert d.serial == serial
    return d


def collect(lab, out, serial):
    cases = r.check(lab, out)
    indexes = r.load(out/"indexes.json")
    assert indexes["freeze"] == r.sha(out/"freeze.json") and r.index_files(out) == indexes["files"]
    folder = out/"phone"
    folder.mkdir(exist_ok=True)
    receipt = folder/("visit-"+str(len(list(folder.glob("visit-*")))))
    receipt.mkdir()
    d = device(lab, receipt, serial)
    assert not d.owner.exists()
    files = {name: lab/"android/bin"/name for name in r.PROGRAMS+r.LIBS}
    files.update({name: lab/name for name in r.MODELS})
    staged = {name: r.sha(path) for name, path in files.items()}
    staged.update(indexes["files"])
    before = d.snapshot()
    r.save(receipt/"setup.json", dict(utc=r.now(), freeze=indexes["freeze"], state=d.health_check(), staged=staged))
    secret = secrets.token_hex(24)
    dest = d.shell(f'''set -e
test "$(id -u)" = 2000
umask 077
dir=$(mktemp -d /data/local/tmp/moltar-natural.XXXXXXXX)
echo {secret} > "$dir/.owner"
echo "$dir"''')
    d.cfg = dict(before=before, dir=dest, secret=secret, staged=staged, serial=d.serial)
    r.save(d.owner, d.cfg)
    try:
        for name, path in files.items():
            d.call("push", str(path), dest+"/"+name)
        d.call("push", str(out/"inputs"), dest+"/")
        d.remote("chmod 700 "+" ".join(r.PROGRAMS))
        assert d.inventory() == staged
        assert d.remote("taskset c0 sh -c 'grep Cpus_allowed_list /proc/self/status'").split()[-1] == b"6-7"
        assert d.remote("taskset c0 ./test_facts").startswith(b"PASS:")
        target = "tcp:"+str(40000+secrets.randbelow(20000))
        local = "tcp:"+d.call("forward", "tcp:0", target).decode().strip()
        d.cfg["link"] = [local, target]
        d.owner.write_text(json.dumps(d.cfg))
        assert d.cfg["link"] in d.links()
        print("Verified", len(staged), "files and native component tests", flush=True)
        for case in cases:
            for arm in r.arms(case["i"], True):
                path = folder/f"{case['i']}-{arm}.json"
                if not path.exists():
                    state = d.health_check()
                    r.save(path, dict(d.post(case, arm), state=state))
        actual = d.inventory()
        assert all(actual[f] == h for f, h in staged.items())
    finally:
        d.cleanup()


if __name__ == "__main__":
    assert __debug__
    parser = argparse.ArgumentParser()
    parser.add_argument("lab", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("serial")
    args = parser.parse_args()
    collect(args.lab.resolve(), args.out.resolve(), args.serial)
